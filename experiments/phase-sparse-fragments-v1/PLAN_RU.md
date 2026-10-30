# Phase/FAS, sparse fragments, compression и tiny raw18

Новый отдельный этап: потолок 17 часов от первого защищённого timing pilot после свежей
нейтральной PRE-рецензии; из них последний час зарезервирован на завершение. До этого
точка отсчёта отсутствует. Прямая новая инструкция пользователя: «увеличить эти 6 часов
до 17 часов». Старый бюджет 12 часов, его anchor/deadline, результаты и исходники
сохраняются без изменения; никакого автоматического продления.

Используется прежний frozen426EOS/72families, те же 10outer/3inner разбиения. Только
outer1/inner1: train249cases/42families, validation129/22; outer48cases/8families
не используется. Этот inner split уже изучался: выводы строго exploratory, не OOF,
не outer-test и не оценка будущего обобщения. Метки, разбиения и core не изменяются.

Phase/FAS здесь означает сохранённые mean и sample variance M2/(n-1) по Q/R/A,
36 decoder blocks ×4096 hidden coordinates. Это block-summary sequence108×8192,
а не полная токенная траектория h. G_unsegmented отсутствует во всех426 случаях.
Каждый блок одной доступной фазы получает единичную позиционную массу; intrinsic
collector means не размножаются по исходному числу токенов. Signed log precedes
train-only scaling; validity masks n==0/n<=1 представлены восемью covariates.

Sparse: сохранённые <=32 выбранных generated-content tokens ×12 blocks ×4096,
native little-endian uint16 bits interpreted as FP16, then float32 and signed log.
K означает максимальную длину одного view; M=ceil(N/K), all j=0..M-1,
view j=[j+tM where j+tM<N]. K1 — каждый selected token отдельно; K2 — пары плюс
непустой хвост. Все позиции встречаются ровно один раз за каждую завершённую эпоху;
четыре views — только microbatch, остальные продолжают обрабатываться. K>=N
совпадает с ALL; phaseK128/256 и sparseK>=64 не включены как дубли.

Anchors: last Q prompt token, last rendered prompt token, last SELECTED generated
content token. Последний anchor не означает последний content token всего ответа.
Три сохранённых vectors36×4096 становятся последовательностью3×147456.

Фиксированная голова: shared trainable projectionP32/P64/P128 -> GELU -> GRU16,
linear(hidden16+8 masks)->logit; padding исключён pack_sequence. AdamW lr.001 wd.1,
seed1143, cap48epochs, patience8 по validation family LL, checkpoint min_delta1e-6,
ReduceLROnPlateau factor.5 patience3 min_lr1e-5. Один конфиг small16; без grid/tuning,
refit или outer predictions. Число независимых семей не увеличивается от P или views.

Loss: inherited-label BCE каждого view, equal family -> case -> position mass,
weight=1/F/num_cases_in_family * len(view)/N; optimizer after8 complete cases,
same len(train)/8 multiplier even for final partial accumulation. Evaluation:
position-weighted sigmoid probabilities -> case -> equal mean cases within family,
threshold .5; family ACC(primary), BA, LL, AUROC, Brier. Все пять paired95% bootstrap
CI conditional on fixed validation-family predictions; не учитывают checkpoint/LR/stop,
examined-split, first-useful-comparison selection или multiple comparisons optimism.
Сохраняются приватно case/family predictions, IDs, fold IDs, scaler и checkpoint.

Нормировка: float64 stable central moments, std и стандартизация float64,
финальные GRU inputs float32; std floor1e-6, clipping[-20,20], missing ->0.
Для каждой координаты масса позиции w/N, invalid positions исключены: case mass
w*valid_count/N. Это явная новая конвенция относительно ancestor per-coordinate
renormalized equal-case mass. В all-finite случае математика идентична. Ручной
пример two equally weighted families, rows [10,NaN] и [20,20]: mean50/3,
variance200/9, coordinate mass.75. Это не ретроспективный вывод о старых опытах.
Из существующего metadata receipt считаются случаи missing phase variance;
старые scientific результаты не переоцениваются.

17 ограниченных endpoint configs: phase ALL/individual/3 pair+remainder P32 и
individualP64; sparse ALL/K1/K2/K4/K8 P32 и K4P64/P128; anchors ALL/3 pair+remainderP32.
Фиксированный priority: phaseALL->individual, sparseALL->K1, sparseALL->K2,
sparseALL->K4; потом остальные phase pairs, phaseP64, sparseK8/P64/P128 и anchors.
Пары phase/anchor заданы label-blind всеми тремя способами. Optional phase-block
K32/K64 удалены, чтобы не раздувать полный cross-product. После actual timing
ROOT замораживает точный comparison prefix, который вмещает resource forecast.

Pilot: не более3 timing fits ×2epochs, phase individualP64, sparseK1P32,
sparseK4P128; zero validation predictions/checkpoints/quality routing.
Hard pilot cutoff=min(new science cutoff,launch+1800s). Pilot заканчивается STOP:
actual timing/resource packet и решение ROOT обязательны до диагностических fits.
Resource heuristic основана на старом timing-only pilot плюс новом bounded CPU
profile и новом pilot: validation/projected fragmentation costs не являются bounds,
projection parameter/AdamW memory учитываются отдельно; live2500MiB GPU reserve.
Старт каждого полного48cap fit требует времени на current+unfinished matched pair
и startup/hash/checkpoint/bootstrap tail. Скрытого уменьшения epoch cap нет.

Prospective useful checkpoint: completed matched pair даёт >=2 дополнительных
правильно classified validation families при LL не хуже. Тогда STOP и решение USER
перед дальнейшим расширением. Incomplete pairs не интерпретируются; отсутствие
сигнала в неполном/малом этапе не является доказательством отсутствия связи.

Raw18 — отдельная уже существующая разрешённая cohort, не расширение core:
18 cases/6families, 4robust/2nonrobust families, 12/6 cases. Q17..32 и G93..96 selected
positions ×36blocks ×4096 h/a/m FP16 vectors. Нельзя обучать classifier, настраивать
порог/параметры или сообщать accuracy/generalization для six-family cohort.
После fresh PRE и отдельного ROOT data/statistics gate допускается bounded descriptive
analysis существующих данных: signed-log per-vector RMS и variance across selected
positions, separately h/a/m ×Q/G, Q-G contrasts, paired case-average then family-average.
Predeclared label contrasts robust-minus-nonrobust на family unit, control tables
original/v01/v02, Q/G length и selected-position coverage; no LLM or collection.
Для18 scalars (2 summaries×3channels×[Q,G,Q-G]) complete family-label permutation
choose(6,2)=15 и max-|standardized contrast| multiplicity correction; сравнение
наблюдательных групп descriptive, family-label exchangeability assumption explicit.
Нет absence proof, classifier claims или причинного вывода. Metadata/first-frame
finite audit не является полным independent raw payload audit; перед любыми statistics
нужны bounded streaming finite/payload checks всех raw datasets (максимум18cases,
CPU-only <=30min внутри научного времени; failure/NaN->STOP). Код статистики пока
не запускается; PRE включает план и исходный metadata receipt.

Защита: exact same-byte JSON/SHA snapshot boundaries, manifest/stamp checks,
full immutable-byte hashing on stage entry/exit once; frequent STOP/deadline only,
current-case stat checks, no whole-cache hash per batch. Suspended Windows child
assigned to private kill-on-close Job, membership verified before native ResumeThread,
STOP/cutoff checked immediately before resume. Exclusive launch claim; loser does
not alter winner STOP/receipt or kill winner. Unassigned own child cleaned on failure.
Old history source/checkpoint/scaler/probability/budget files remain immutable.
Actual external helper source is included in PRE; byte execution uses validated
snapshot. Python-imported ancestors are filesystem imports; packet does not claim
forensic isolation of those loader snapshots. Positive gates stay false in preparation.
