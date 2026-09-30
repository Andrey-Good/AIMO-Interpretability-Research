# Независимый pre-run review: activation-differences-study-v1

Вердикт: **GO** для одного ограниченного exploratory full run по точному пакету ниже.
Пакет SHA256: `5498b7d2aa2dcafab649ec3c63bbf92cc0db13ef97b5aadc3d1ce624f8b091ee`.
Дата: 2026-09-30. Блокирующих FIX не обнаружено.

Проверены фактические `research/activation_differences.py`, `activation_differences_predictor.py`, `activation_differences_run.py`, registry и нейтральный пакет. Старые critique/checkpoint-review и интерпретации результатов не читались. Код, labels, splits и коммиты не изменялись.

Проверки и свидетельства:
- `binding_preflight` прошёл: SHA пакета, три code SHA, все binding hashes, feature version, 20 heads/200 fits/24 BY tests.
- Независимо сверены 417 уникальных cases, 72 families, family balance 36/36; ready labels совпали с source mapping, source rows и selection-manifest.
- Во frozen folds train/inner-val/test раздельны, покрывают ровно 72 семьи и имеют оба класса; одна test assignment на семью. Test membership независимо совпал с обоими сохранёнными OOF источниками; их scores не анализировались.
- Все 42 пилотных NPZ прошли `audit_case_cache`: exact case/source/version/schema/registry SHA и finite-count контракты; 42 текущих case caches, `oof-progress.json` отсутствует.
- `features.synthetic_checks`, `predictor.synthetic_checks`, `run.synthetic_checks` прошли. Выполнены только toy metrics/bootstrap и проверки численной корректности; реальных fits/evaluations/inference не было.
- Extractor label-blind; file/manifest/payload SHA, closed EOS, masks/counts, FP16 bit encoding, raw consistency и phase-energy identity проверяются до inference. Remaining 375 cases должны пройти те же проверки; это ещё не проверенный полный корпус.
- Case features усредняются по finite наблюдаемым вариантам внутри семьи; каждая семья — одна строка с равным весом. Counts и any-case-missing сохраняются. Case tracing не объявляется отдельными predictions.
- Imputation, constant drop, z-score, block scaling и interaction transforms используют только existing train IDs. Inner-val не используется. Ablations убирают группу, её scalar mains и все interactions с её operands. Никакого tuning/screening/calibration нет.
- Early heads используют только prompt Q и первые min(G,256) исходных шагов; tail/phase/end/sparse/full G в их design отсутствуют. Однако выбранный accepted-EOS набор вариантов остаётся частью estimand.
- Scalar effect — family robust-minus-nonrobust; inference без имputation. Permutation p разрешён только complete/nonconstant 72-family scalar; invalid/constant tests имеют p=1 и остаются в BY(m=24). Двусторонняя +1 permutation формула и BY монотонная коррекция реализованы правильно.
- Scalar bootstrap class-stratified по семьям, pointwise CI. Standardized effect использует pooled within-class sample variance. Missingness и observed n выводятся отдельно.
- OOF audit проверяет exact family/head/fold/label, уникальность и допустимые probabilities. Primary pooled-family AUROC/logloss и secondary mean-fold AUROC разделены. Paired bootstrap использует одни и те же class-stratified индексы для обеих heads.
- Ресурсные guards ограничивают 8h total, stages 4/2/2h, 8 CPU threads, peak RSS 12GiB и scratch 4GiB. Учтены 118.087s прошлой extraction/rework; точные пилотные caches повторно используются, несовместимые версии отклоняются. Новый fit run при имеющемся fit progress запрещён.

Одна неблокирующая численная оговорка:
- Unit projections применяют `divide(vector,norm)` с порогом norm>1e-12, тогда как schema обобщённо пишет energy<=1e-12 для directions. Cosine функции уже проверяют energy>1e-12 корректно. Для этого корпуса существенного влияния не ожидается: label-blind pilot minimum positive vector norm summary=2.12649, minimum positive phase log1p(mean energy)=3.99846. Не утверждать, что projection zero-energy threshold побитово совпадает с cosine threshold; это крайний случай, не выявленная ошибка реальных данных.

Обязательные границы выводов:
- GO подтверждает пригодность запуска, а не правильность ещё не полученных результатов; отдельный новый post-run review обязателен.
- Только exploratory ассоциация с historical_robust в выбранных accepted-EOS 72 семьях; происхождение grading/исторических ответов/overlap неизвестно, перенос на исходные 137 семей или новую устойчивость не установлен.
- Global label permutations предполагают exchangeability для marginal null; BY не исправляет отбор гипотез/корпуса, collector/limit/length confounding или неизвестное происхождение labels.
- 24 scalar CI и predictor comparison CI pointwise, не simultaneous. Все heads и comparisons показывать; лучший head/положительный CI не является подтверждённым победителем после поиска среди 20 heads.
- Fixed-OOF bootstrap не учитывает неопределённость переобучения, shared CV training sets или исторический выбор метода; условность CI сохранять явно.
- Raw: только descriptive 18 cases/6 families. Residuals, length bins, combinations и maps — descriptive; отсутствие overlap исключает вывод об отделении от условий сбора.
- Старый GRU усредняет case probabilities в family score; здесь prediction делается после усреднения case features. Единица pooled family AUROC сопоставима при exact families/folds, но методы/агрегация входов различны. Mean-fold AUROC нельзя подставлять вместо pooled AUROC. Межэкспериментальный paired вывод требует совпадающих OOF family rows и отдельного пересчёта, которого этот run не делает.
- При corruption/nonfinite source, leakage, convergence failure или budget ceiling остановиться; сохранять partial status, не расширять бюджет и не менять метод молча.

Состояние после review: реальные predictor fits=0; real predictor evaluations=0; real statistical inference=0. Единственные записи проверки — toy synthetic-report и этот документ.
