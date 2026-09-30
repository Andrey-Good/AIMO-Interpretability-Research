# Независимая проверка checkpoint перед запуском

Дата: 2026-09-30. Reviewer: GPT-6.1 Sol, отдельный контекст без прежней критики.
Вердикт: **FIX**. Запуск fit/inference пока не одобрен; разрешена техническая доработка ниже.
Проверка относится к нейтральному packet и двум указанным в нём source hashes.
Незавершённые драйвер, OOF bootstrap и report wiring этим review не проверены.

## Проверенные свидетельства

- Фактические hashes обоих модулей, registry и всех label-provenance источников совпадают с packet.
- Проверены 417 уникальных case IDs, 72 семьи, 36/36 labels; 10 folds покрывают каждую семью ровно одним test assignment.
- Train/inner-val/test непересекающиеся, покрывают все семьи; в каждом разделе оба класса.
- Извлечение label-blind; источник сохраняет manifest/payload/file checks и native FP16 reinterpretation.
- Pilot выбран как первые 42 SHA256(`pilot-v1|case_id`), без labels; все 42 NPZ имеют одинаковую длину 49599 и finite_counts, без Inf.
- Прочитаны shapes одного pilot H5: phase h=(4,147456), geometry=(4,468), anchors=(3,36,4096), sparse=(32,12,4096), generated geometry=(G,36,13), output=(G,4), top ranks=(G,20).
- Независимо выполнены только имеющиеся synthetic checks и узкие synthetic reproductions. Ни fits, ни predictor metrics, ни inference не запускались.
- Family mean имеет равный вес семей и сохраняет any-case missingness; raw не попадает в predictors.
- Normalization/imputation/constant removal и interaction clipping/products используют только train.
- Предзаданы 20 heads, 200 fits, C=.1/L2/liblinear; inner-val не используется, screening/tuning отсутствуют.
- Scalar inference использует family units, 4999 global permutations, +1 correction, BY с m=24 и p=1 для missing/constant tests; bootstrap стратифицирован по historical class.
- Early heads используют первые min(256,G) исходных steps и Q count, без final phase summaries/anchors/sparse. Они всё равно условны на accepted-EOS набор доступных вариантов.

## Исправить до продолжения

1. **Cosine нарушает зарегистрированный порог.** `activation_differences.py:70` и `:83` проверяют sqrt(Ea*Eb)>1e-12, хотя registry требует каждую энергию Ea,Eb>1e-12.
   Reproduction: a=[1e-7,0], b=[1e3,0] даёт cosine=1 при Ea=1e-14; должен быть NaN.
   То же воспроизводится для geometry cos_ra с r2=1e-14, a2=1e6, ra=1e-4.
   Применить отдельные energy-valid masks ко всем шести geometry cosines и vector cosine; проверить нуль, одну малую/одну большую норму и обычный случай.
   Это исправление numerics по уже заданному контракту, без изменения labels/heads/threshold.

2. **Неполный зарегистрированный output catalogue.** `activation_differences.py:186` оставляет только mean в relative bins.
   Registry `top_rank_expansion` требует 5 statistics × 11 windows; в фактическом schema `output/relative_bin0/entropy/` есть лишь mean.
   Добавить sample_sd/q10/q50/q90 в восемь relative bins всех output/rank columns для descriptive coverage.
   Для predictor O оставить только bin means, как требует `head_features.O`: новые non-mean bin columns должны иметь group=None.
   Нельзя смешивать старые 42 caches и расширенный schema. Пересчитать/проверяемо дополнить pilot label-blind, сохранить новый schema/hash и затраты повторной работы.

3. **Перед статистическим исполнением нужен законченный binding preflight/resumption driver.** Сейчас `require_review(True)` лишь bool, `family_table()` доверяет schema/membership/NPZ; partial результаты и resource checks оставлены будущей обвязке.
   Driver обязан сверить текущие registry/code/input/fold/schema hashes с принятыми версиями; привязать каждый cache к case/source hash и версии feature math, отклонить stale/mixed caches.
   После исправлений сохранить новый packet/source snapshot и указать, что именно изменилось; не переносить старое review approval на произвольные новые изменения.
   Перед effects/fits проверить все 417 caches, exact 72-family universe/36+36, consistent labels, schema/vector lengths, отсутствие Inf и допустимую missingness; NaN разрешён только как зарегистрированный undefined feature.
   Проверить сохранённые folds против замороженных membership; не переопределять splits и не использовать historical scores для selection.

## Обязательная приёмка ещё не написанной обвязки

- Сначала class×collector×limit/length/phase missingness/variant coverage, включая mixed families; не выдавать marginal permutation за conditional или causal test.
- Измеряемые cumulative wall/RSS/scratch caps: 8h всего, стадии 4h/2h/2h, 12GiB/4GiB и CPU8; проверять между cases/fits и внутри длинных inference/bootstrap циклов.
- Сохранять private records/transforms и fit ledger постепенно; после ConvergenceWarning/cap failure не терять готовые folds и не делать silent retuning.
- OOF аудит: 72 уникальные семьи на каждый из 20 heads и constant, exact fold membership, конечные вероятности [0,1], matching label/order для paired differences.
- Primary pooled family AUROC/logloss; fold AUROC и mean-fold отдельно. Paired baseline L/EL и INT−ALL по registry; 2000 paired class-stratified fixed-OOF bootstraps без refitting uncertainty.
- Все 24 scalar rows, включая invalid p=1; no predictor/map/interaction p-values. Все 12 interactions и descriptive catalogue coverage, raw как descriptive/absent, sensitivity status и finite counts.
- Статистическая функция сейчас hardcodes seeds/counts; preflight должен явно требовать их равенство registry либо брать их из frozen registry, чтобы report не описывал другие настройки.
- Синтетически проверить новый OOF/bootstrap/summary wiring на известном toy fixture без real predictions; coordinator принимает diff и свидетельства до первого fit/inference. Нынешний review не одобряет невидимый будущий код.

## Границы вывода и бюджет

По packet: pilot 57.65s, peak RSS 0.72GiB, cache 13.60MiB, прогноз total 15191s (~4.22h) внутри 8h.
Это предварительный прогноз, не проверенная скорость 200 fits; Windows IO transfer bytes не доказательство physical disk service.
Происхождение historical labels частично неизвестно, 15 случаев отсутствуют, CV уже exploratory, accepted-EOS selection и переменная variant coverage остаются ограничениями.
При исправленных пунктах 1–2, проверяемом preflight и приёмке завершённой обвязки метод может продолжаться в прежних границах.
Нельзя признавать новую устойчивость, перенос на 137 семей, причинность или независимое подтверждение по этим данным.
Нужен предусмотренный другой post-run reviewer по фактическим артефактам до признания результата.
