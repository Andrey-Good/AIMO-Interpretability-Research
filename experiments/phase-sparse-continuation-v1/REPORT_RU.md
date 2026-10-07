# Phase/sparse — фактическое продолжение и recovery04, POST принят с ограничениями

Завершены 6/6 новых уникальных endpoints и 5/5 оставшихся сравнений. Новых fit attempts всего 7: первая K1 попытка оборвалась после5 эпох, вторая — отдельный fresh attempt; partial не интерпретируется как endpoint.
Recovery supervisor: returncode=0, cleanup=True. Исходный plan03 остался stale running: его exit/cause/cleanup неизвестны, внешний обрыв launcher — только гипотеза.
Sparse ALL и два ранее принятых phase-контроля переиспользованы по точным checkpoint/scaler/receipt/config/seed/source/IDs/epoch-LR hashes, без retrain/inference/rescore. Математика fit/predict/metrics не менялась. Useful не приостанавливал и не перенаправлял fixed schedule.

|Endpoint|ACC|BA|LL|AUROC|Brier|epochs/best|
|---|---:|---:|---:|---:|---:|---:|
|phase_all_p32|0.54545455|0.54545455|0.65859175|0.61983471|0.23373636|10/2|
|phase_individual_p32|0.68181818|0.68181818|0.60943911|0.83471074|0.21047697|10/2|
|sparse_all_p32|0.59090909|0.59090909|0.68608019|0.57851240|0.24631377|14/6|
|sparse_k1_p32|0.68181818|0.68181818|0.63684256|0.74380165|0.22239053|10/2|
|sparse_k2_p32|0.72727273|0.72727273|0.62609393|0.76033058|0.21741207|10/2|
|sparse_k4_p32|0.72727273|0.72727273|0.60858815|0.84297521|0.20889751|10/2|
|phase_pair01_remainder_p32|0.77272727|0.77272727|0.59171739|0.80165289|0.20095874|10/2|
|phase_individual_p64|0.72727273|0.72727273|0.62595237|0.70247934|0.21794973|10/2|

**sparse_all_p32 → sparse_k1_p32**, fragmentation_same_projection; useful_signal=True (только annotation).
- accuracy: delta=0.09090909; CI95=[-0.13636364,0.27272727].
- balanced_accuracy: delta=0.09090909; CI95=[-0.13636364,0.27272727].
- logloss: delta=-0.04923764; CI95=[-0.09334902,-0.00727743].
- AUROC: delta=0.16528926; CI95=[-0.00020661,0.36363636].
- Brier: delta=-0.02392324; CI95=[-0.04567696,-0.00316658].

**sparse_all_p32 → sparse_k2_p32**, fragmentation_same_projection; useful_signal=True (только annotation).
- accuracy: delta=0.13636364; CI95=[-0.04545455,0.31818182].
- balanced_accuracy: delta=0.13636364; CI95=[-0.04545455,0.31818182].
- logloss: delta=-0.05998627; CI95=[-0.11480224,-0.00648327].
- AUROC: delta=0.18181818; CI95=[0.01632231,0.37190083].
- Brier: delta=-0.02890171; CI95=[-0.05547322,-0.00320662].

**sparse_all_p32 → sparse_k4_p32**, fragmentation_same_projection; useful_signal=True (только annotation).
- accuracy: delta=0.13636364; CI95=[-0.09090909,0.31818182].
- balanced_accuracy: delta=0.13636364; CI95=[-0.09090909,0.31818182].
- logloss: delta=-0.07749205; CI95=[-0.12675312,-0.03216770].
- AUROC: delta=0.26446281; CI95=[0.09917355,0.46280992].
- Brier: delta=-0.03741626; CI95=[-0.06141097,-0.01522368].

**phase_all_p32 → phase_pair01_remainder_p32**, fragmentation_same_projection; useful_signal=True (только annotation).
- accuracy: delta=0.22727273; CI95=[0.04545455,0.40909091].
- balanced_accuracy: delta=0.22727273; CI95=[0.04545455,0.40909091].
- logloss: delta=-0.06687436; CI95=[-0.13681172,0.02014677].
- AUROC: delta=0.18181818; CI95=[0.02479339,0.38016529].
- Brier: delta=-0.03277763; CI95=[-0.06493670,0.00761079].

**phase_individual_p32 → phase_individual_p64**, same_individual_views_projection_and_capacity_change; useful_signal=False (только annotation).
- accuracy: delta=0.04545455; CI95=[-0.09090909,0.18181818].
- balanced_accuracy: delta=0.04545455; CI95=[-0.09090909,0.18181818].
- logloss: delta=0.01651326; CI95=[-0.03863954,0.06820816].
- AUROC: delta=-0.13223140; CI95=[-0.29752066,0.00000000].
- Brier: delta=0.00747276; CI95=[-0.01839779,0.03100804].

CI — paired5000 bootstrap перевыборок fixed family predictions: 22 рассмотренных inner-validation семейств (129 cases, 11/11 классов), threshold.5. Train249/42; outer48/8 не использован. ACC/BA/AUROC/Brier используют raw probabilities, LL — только local clipping. Дополнительные views/cases не увеличивают независимое N. Интервалы не включают examined-split/checkpoint/LR/seed/retraining/multiplicity optimism. Нет outer/generalization/causal/global-negative вывода. Plateau не доказывает сходимость.
Phase ALL —108 Q/R/A block-summary rows (mean+sample variance,width8192); individual —3×36 rows. Это не token trajectories/full-answer h. SparseK1 каждый saved selected token; K2/K4 max-view-length interleave всех j/tails. Micro4 не cap; optimizer accumulation8 complete cases; equal-family/case/position mass; train centralfloat64 scaler. P64/P32 individual сохраняет те же views, но меняет размер проекции и число обучаемых параметров/ёмкость модели. Это не изолированное доказательство эффекта compression; имя contrast в frozen result сохранено как историческая метка.
Original17 не объявляются выполненными: pair02/pair12,K8,sparseP64/P128 и anchors omitted по resource-only принятому порядку. Raw18 выполнен и отдельно принят как descriptive-only: 18 cases в 6 независимых семействах (4 robust/2 nonrobust), по 3 повторных style views. Это другая группа и другая единица статистического анализа, чем predictor129 cases/22 семейства; N этих двух опытов не объединяется.
Originalanchor=1791376709.087612; scienceend=1791434309.087612; finalend=1791437909.087612; reserve3600. Дедуп completed ALL, один разрешённый fresh K1 attempt, no RNG resume/reanchor/extension/hidden epoch shortening.
Другой свежий actual POST проверил результаты; ROOT после передачи замечаний пользователю принял только диагностические наблюдения на фиксированных рассмотренных 129 cases/22 inner-validation семействах. Raw18 имеет отдельную приёмку на 18 cases/6 семействах. Probabilities/family/fold IDs/checkpoints приватны и не входят в Git.
