# Различия активаций и historical_robust

**Расчёты приняты независимой итоговой проверкой; оговорка о G-моделях внесена.**

Анализ: 417 accepted-EOS случаев, 72 семьи (36 robust / 36 nonrobust). Метка историческая: это ассоциация с имеющейся historical_robust, а не оценка правильности конкретного ответа или доказательство новой устойчивости.

Единица анализа — семья. Сначала признаки усредняются по конечным наблюдениям случая, затем по доступным случаям семьи; семьи имеют одинаковый вес. Missing не заменяются нулём для effects. Основной predictor требует полного EOS-ответа и набора доступных вариантов. Early использует первые min(G,256) исходных шагов и Q count, но набор вариантов всё равно выбран по accepted-EOS.

## Что установил этот метод

Length baseline: AUROC=0,6620. Этот метод **не подтвердил добавку над длиной** для output/activation blocks или заданных products. Все 24 scalar BY q=1. Это не доказательство отсутствия информации: uncertainty, ограничения корпуса и нестабильность G-моделей сохраняются.

51 178 catalogue columns — описательные сводки, производные и compact-head duplicates; это **не 51 тысяча формальных гипотез**. Формальных scalar tests ровно 24. «Подтверждено» ниже относится к независимому пересчёту числа CV, а не к новой устойчивости.

| Группа | Что у нас / тип проверки | Результат | Добавка length | CI95 | Статус |
|---|---|---|---|---|---|
| Длина полного ответа | 4 log-length/count features + 3 phase missing flags; 72 семьи; existing family CV, fixed L | L: AUROC=0.6620; logloss=0.6584 | baseline | нет предзаданного absolute CI | подтверждено: число CV, не новая устойчивость |
| Output O | logZ/entropy/surprisal, top20 logits/probabilities, ID summaries и окна; 7 scalar tests + LO−L | LO AUROC=0.6628; entropy effect=+0.01198, BY q=1 | ΔAUROC=0.0008; Δlogloss=-0.0015 | ΔAUROC [-0.0193; 0.0224]; Δlogloss [-0.0091; 0.0072] | неустановлено |
| Geometry G | 13 каналов/36 блоков, cosine/ratio/Gram, phase mean/variance; 10 scalar tests + LG−L | LG AUROC=0.6358; s15 effect=−0.18631, CI [−0.33190; −0.05311], BY q=1; G numerical instability | ΔAUROC=-0.0262; Δlogloss=0.4951 | ΔAUROC [-0.0856; 0.0147]; Δlogloss [-0.0032; 1.4861] | неустановлено |
| Векторные сводки V | phase h moments/projections, 3 anchors, sparse snapshots; 7 scalar tests + LV−L | LV: AUROC=0.6767; logloss=0.6504 | ΔAUROC=0.0147; Δlogloss=-0.0080 | ΔAUROC [-0.0177; 0.0478]; Δlogloss [-0.0180; 0.0027] | неустановлено |
| Все группы O+G+V | заданные компактные блоки; family features до fitting; ALL−L | ALL AUROC=0.6458; logloss=1.1458; одна p=0 ошибка даёт 43.69% loss | ΔAUROC=-0.0162; Δlogloss=0.4874 | ΔAUROC [-0.0810; 0.0401]; Δlogloss [-0.0194; 1.4854] | неустановлено |
| 12 сочетаний | 6 пар, 3 тройки, 3 четвёрки; fixed products и ablations; descriptive regimes + INT−L и INT−ALL | INT AUROC=0.6265; INT−ALL ΔAUROC=−0.01929, CI [−0.05247; +0.01080] | ΔAUROC=-0.0355; Δlogloss=0.5047 | ΔAUROC [-0.1027; 0.0309]; Δlogloss [-0.0182; 1.5161] | неустановлено |
| Raw h/a/m | 18 случаев/6 семей: 2 nonrobust, 4 robust; Q/generated, 36 блоков; norms/coordinate quantiles/projections/pair cosines; no p/head | только описательные сводки | не проверяется отдельной головой | не рассчитывался | ограничен охват; только описательно |
| Early length baseline | первые min(G,256) исходных шагов и prompt Q count; existing family CV, fixed EL; EOS-selected variants | EL: AUROC=0.6875; logloss=0.6490 | baseline | нет предзаданного absolute CI | подтверждено: число CV, условно на EOS selection |
| Early output/geometry | ELO/ELG/EALL; без total G/tail/final phase/anchors; ELO−EL; ELG/EALL отдельно в полной таблице | ELO: AUROC=0.6890; logloss=0.6485 | ΔAUROC=0.0015; Δlogloss=-0.0004 | ΔAUROC [-0.0386; 0.0409]; Δlogloss [-0.0119; 0.0129] | неустановлено |
| Length/provenance controls | class×collector×limit, mixed families, quintile overlap, residual means; descriptive + diagnostic provenance heads | только описательные сводки | не проверяется отдельной головой | не рассчитывался | только описательно |
| 51 178 catalogue columns | все сохранённые группы, окна/глубины/quantiles/projections; включая производные и compact-head duplicates; описательные class summaries; формальных scalar tests ровно 24 | 24/24 BY q=1; после BY ни одно scalar отличие не установлено | не проверяется отдельной головой | не рассчитывался | только описательно; scalar отличия неустановлены |

## Численная нестабильность geometry heads

G-содержащие модели дают для одной held-out robust семьи вероятность 0; эта строка в ALL составляет 43,69% суммарного logloss. В fold10 имеются крайне большие standardized test geometry values: до block scaling один G/Q variance |z|=79 659 812,18, после scaling max |test design|=3 319 158,84. Поэтому ухудшение logloss зависит от уверенной ошибки/экстраполяции; оно не доказывает отсутствия сигнала в geometry. Полная диагностика причины по H5 не проводилась. Данные, модели и официальные OOF-метрики сохранены без исключения этой семьи.

У ALL официальные AUROC=0,6458 и logloss=1,1458 относятся ко всем 72 held-out семейным строкам. Никакой trimmed результат не подменяет основной. Диагностику source/moments и устойчивого preprocessing можно рассматривать только как отдельный согласованный опыт.

## Охват числовых групп

| Группа | Признаков | Семьи nonrobust / robust с наблюдениями | Статус |
|---|---:|---:|---|
| Компактный geometry predictor block | 468 | 36 / 36 | {"descriptive": 468} |
| Length baseline | 7 | 36 / 36 | {"constant": 3, "descriptive": 4} |
| Три anchors и направления между ними | 1404 | 36 / 36 | {"descriptive": 1404} |
| 12 cosine/ratio/Gram quantities | 2880 | 36 / 36 | {"descriptive": 2880} |
| Early output/geometry | 166 | 36 / 36 | {"descriptive": 166} |
| Early length | 2 | 36 / 36 | {"descriptive": 1, "constant": 1} |
| Все 13 geometry channels по времени и глубине | 28600 | 36 / 36 | {"descriptive": 28600} |
| Energy log1p / signed dot asinh | 481 | 36 / 36 | {"descriptive": 481} |
| Категориальные token ID summaries | 72 | 36 / 36 | {"descriptive": 60, "constant": 12} |
| Counts, masks, roles, availability, positions | 26 | 36 / 36 | {"descriptive": 17, "constant": 9} |
| next_token | 78 | 36 / 36 | {"descriptive": 78} |
| Выходное распределение и все top20 ранги | 2695 | 36 / 36 | {"descriptive": 2620, "constant": 75} |
| Фазовые geometry mean/variance и contrasts | 4680 | 36 / 36 | {"descriptive": 3744, "absent": 936} |
| Фазовые h mean/variance/directions/projections | 2016 | 36 / 36 | {"descriptive": 2016} |
| Геометрия условия Q | 2600 | 36 / 36 | {"descriptive": 2600} |
| Raw Q/generated h/a/m, только descriptive | 4104 | 2 / 4 | {"descriptive": 4104} |
| s01_entropy | 1 | 36 / 36 | {"descriptive": 1} |
| s02_surprisal | 1 | 36 / 36 | {"descriptive": 1} |
| s03_margin | 1 | 36 / 36 | {"descriptive": 1} |
| s04_tail_mass | 1 | 36 / 36 | {"descriptive": 1} |
| s05_entropy_sd | 1 | 36 / 36 | {"descriptive": 1} |
| s06_entropy_slope | 1 | 36 / 36 | {"descriptive": 1} |
| s07_entropy_late_early | 1 | 36 / 36 | {"descriptive": 1} |
| s08_loga2 | 1 | 36 / 36 | {"descriptive": 1} |
| s09_logm2 | 1 | 36 / 36 | {"descriptive": 1} |
| s10_logr2 | 1 | 36 / 36 | {"descriptive": 1} |
| s11_logh2 | 1 | 36 / 36 | {"descriptive": 1} |
| s12_cosam | 1 | 36 / 36 | {"descriptive": 1} |
| s13_cosra | 1 | 36 / 36 | {"descriptive": 1} |
| s14_cosrm | 1 | 36 / 36 | {"descriptive": 1} |
| s15_update_ratio | 1 | 36 / 36 | {"descriptive": 1} |
| s16_branch_cancel | 1 | 36 / 36 | {"descriptive": 1} |
| s17_cosrh | 1 | 36 / 36 | {"descriptive": 1} |
| s18_R_mean_norm | 1 | 36 / 36 | {"descriptive": 1} |
| s19_R_trace_var | 1 | 36 / 36 | {"descriptive": 1} |
| s20_R_cancellation | 1 | 36 / 36 | {"descriptive": 1} |
| s21_QR_cos | 1 | 36 / 36 | {"descriptive": 1} |
| s22_RA_cos | 1 | 36 / 36 | {"descriptive": 1} |
| s23_anchor_QG_cos | 1 | 36 / 36 | {"descriptive": 1} |
| s24_sparse_adj_cos | 1 | 36 / 36 | {"descriptive": 1} |
| Sparse first/hash/last snapshots | 864 | 36 / 36 | {"descriptive": 864} |
| Collector/limit category proportions | 11 | 36 / 36 | {"descriptive": 11} |

Полный catalogue с family class means, sample SD, q10/q50/q90, finite counts и missingness сохранён приватно: `descriptive-family-catalogue.csv`. Внутрисемейная вариация сохранена в `within-family-variant-variance.npz`. Координатные распределения и восемь фиксированных projections реально вычислены; outcome-driven coordinate scan/PCA не выполнялся. Raw — 18 случаев, 6 семей (2 nonrobust / 4 robust), только descriptive. Sparse — выбранные snapshots, не полная token trajectory.

## Предзаданные scalar effects

Effect = robust−nonrobust mean семей; standardized effect делит difference на pooled within-class family SD. CI95 pointwise, 2000 class-stratified family bootstraps; intervals не simultaneous.

| Scalar | Effect | Standardized | CI95 | p | BY q | Статус |
|---|---:|---:|---|---:|---:|---|
| s01_entropy | 0.0120 | 0.2348 | [-0.0108; 0.0347] | 0.32860 | 1.00000 | completed; n=[36, 36] |
| s02_surprisal | 0.0060 | 0.2474 | [-0.0048; 0.0167] | 0.30120 | 1.00000 | completed; n=[36, 36] |
| s03_margin | -0.1063 | -0.1087 | [-0.5566; 0.3344] | 0.65420 | 1.00000 | completed; n=[36, 36] |
| s04_tail_mass | -0.0000 | -0.1536 | [-0.0001; 0.0000] | 0.52260 | 1.00000 | completed; n=[36, 36] |
| s05_entropy_sd | 0.0040 | 0.0914 | [-0.0148; 0.0234] | 0.69800 | 1.00000 | completed; n=[36, 36] |
| s06_entropy_slope | 0.0239 | 0.3992 | [-0.0028; 0.0498] | 0.10300 | 1.00000 | completed; n=[36, 36] |
| s07_entropy_late_early | -0.0038 | -0.0766 | [-0.0254; 0.0188] | 0.75520 | 1.00000 | completed; n=[36, 36] |
| s08_loga2 | -0.0082 | -0.1951 | [-0.0279; 0.0114] | 0.41480 | 1.00000 | completed; n=[36, 36] |
| s09_logm2 | -0.0331 | -0.3885 | [-0.0708; 0.0056] | 0.10660 | 1.00000 | completed; n=[36, 36] |
| s10_logr2 | -0.0148 | -0.3418 | [-0.0341; 0.0048] | 0.15620 | 1.00000 | completed; n=[36, 36] |
| s11_logh2 | -0.0166 | -0.3674 | [-0.0365; 0.0038] | 0.12960 | 1.00000 | completed; n=[36, 36] |
| s12_cosam | 0.0010 | 0.2657 | [-0.0006; 0.0026] | 0.26420 | 1.00000 | completed; n=[36, 36] |
| s13_cosra | 0.0127 | 0.4615 | [0.0007; 0.0254] | 0.04900 | 1.00000 | completed; n=[36, 36] |
| s14_cosrm | -0.0050 | -0.3225 | [-0.0120; 0.0019] | 0.17560 | 1.00000 | completed; n=[36, 36] |
| s15_update_ratio | -0.1863 | -0.6053 | [-0.3319; -0.0531] | 0.01220 | 1.00000 | completed; n=[36, 36] |
| s16_branch_cancel | 0.0006 | 0.1601 | [-0.0009; 0.0022] | 0.50180 | 1.00000 | completed; n=[36, 36] |
| s17_cosrh | 0.0006 | 0.3062 | [-0.0003; 0.0016] | 0.19880 | 1.00000 | completed; n=[36, 36] |
| s18_R_mean_norm | -0.0098 | -0.2667 | [-0.0267; 0.0069] | 0.25740 | 1.00000 | completed; n=[36, 36] |
| s19_R_trace_var | 0.0295 | 0.1376 | [-0.0684; 0.1285] | 0.55160 | 1.00000 | completed; n=[36, 36] |
| s20_R_cancellation | -0.0076 | -0.1933 | [-0.0249; 0.0098] | 0.41640 | 1.00000 | completed; n=[36, 36] |
| s21_QR_cos | 0.0065 | 0.4488 | [-0.0000; 0.0134] | 0.06060 | 1.00000 | completed; n=[36, 36] |
| s22_RA_cos | 0.0003 | 0.0294 | [-0.0036; 0.0044] | 0.90920 | 1.00000 | completed; n=[36, 36] |
| s23_anchor_QG_cos | -0.0028 | -0.1626 | [-0.0102; 0.0049] | 0.50320 | 1.00000 | completed; n=[36, 36] |
| s24_sparse_adj_cos | 0.0009 | 0.0729 | [-0.0046; 0.0064] | 0.75560 | 1.00000 | completed; n=[36, 36] |

Ровно 24 tests: 4999 global label permutations, двусторонний mean difference, +1 correction, minimum p=0,0002. BY с m=24 учитывает произвольную зависимость; invalid/constant tests остаются с p=1. Это marginal reference при предположении exchangeability. BY не снимает collector/limit/length confounding и исторический отбор гипотез/корпуса. Для maps, combinations и predictors p/q не рассчитываются.

## Предикторы и добавка сверх length

Все 20 конфигураций × 10 существующих folds = 200 fits. Constant — доля robust в existing train. Train/inner-val/test семей раздельны; inner-val не используется. Imputation, flags, constant removal, z-score, block scaling и products обучаются только на train. L2 LogisticRegression: C=0,1, liblinear, max_iter=2000, tol=1e-6, seed93002; tuning/screening/calibration отсутствуют.

| Head | Pooled family AUROC | Logloss | AP | Brier | Balanced acc .5 | Mean fold AUROC |
|---|---:|---:|---:|---:|---:|---:|
| constant | 0.4321 | 0.6952 | 0.4661 | 0.2510 | 0.4444 | 0.5000 |
| L | 0.6620 | 0.6584 | 0.6090 | 0.2329 | 0.5972 | 0.6687 |
| LO | 0.6628 | 0.6569 | 0.6037 | 0.2320 | 0.6111 | 0.6750 |
| LG | 0.6358 | 1.1535 | 0.5900 | 0.2452 | 0.5833 | 0.6646 |
| LV | 0.6767 | 0.6504 | 0.6015 | 0.2290 | 0.6111 | 0.6896 |
| ALL | 0.6458 | 1.1458 | 0.5697 | 0.2413 | 0.6389 | 0.6500 |
| INT | 0.6265 | 1.1631 | 0.5579 | 0.2471 | 0.6389 | 0.6604 |
| INT_noO | 0.6204 | 1.1455 | 0.5466 | 0.2420 | 0.6389 | 0.6437 |
| INT_noG | 0.6597 | 0.6845 | 0.5835 | 0.2378 | 0.6250 | 0.6604 |
| INT_noV | 0.6265 | 1.1526 | 0.5570 | 0.2449 | 0.6250 | 0.6521 |
| L_entropy | 0.6520 | 0.6594 | 0.5845 | 0.2331 | 0.6250 | 0.6813 |
| L_margin | 0.6489 | 0.6636 | 0.5843 | 0.2351 | 0.6250 | 0.6583 |
| L_a2 | 0.6512 | 0.6583 | 0.5955 | 0.2330 | 0.6250 | 0.6521 |
| L_cosam | 0.6435 | 0.6513 | 0.6039 | 0.2302 | 0.6667 | 0.6792 |
| L_cancel | 0.6358 | 0.6648 | 0.5816 | 0.2359 | 0.5694 | 0.6708 |
| EL | 0.6875 | 0.6490 | 0.6517 | 0.2286 | 0.6250 | 0.6646 |
| ELO | 0.6890 | 0.6485 | 0.6330 | 0.2280 | 0.5972 | 0.6979 |
| ELG | 0.6836 | 0.6526 | 0.6348 | 0.2302 | 0.5556 | 0.7042 |
| EALL | 0.6821 | 0.6526 | 0.6186 | 0.2299 | 0.5972 | 0.6813 |
| L_provenance | 0.6605 | 0.6632 | 0.6165 | 0.2346 | 0.6250 | 0.6875 |
| ALL_provenance | 0.6466 | 1.1511 | 0.5819 | 0.2434 | 0.6250 | 0.6562 |

Primary — pooled family OOF AUROC/logloss. Mean-fold AUROC — другая агрегация; per-fold значения сохранены отдельно. Здесь один family score получается после усреднения case features. Старые GRU family scores усредняли case probabilities: методы/агрегации различны, прямой paired межэкспериментальный вывод не выполнялся.

| Head − baseline | Δ AUROC | CI95 | Δ logloss | CI95 |
|---|---:|---|---:|---|
| LO − L | 0.0008 | [-0.0193; 0.0224] | -0.0015 | [-0.0091; 0.0072] |
| LG − L | -0.0262 | [-0.0856; 0.0147] | 0.4951 | [-0.0032; 1.4861] |
| LV − L | 0.0147 | [-0.0177; 0.0478] | -0.0080 | [-0.0180; 0.0027] |
| ALL − L | -0.0162 | [-0.0810; 0.0401] | 0.4874 | [-0.0194; 1.4854] |
| INT − L | -0.0355 | [-0.1027; 0.0309] | 0.5047 | [-0.0182; 1.5161] |
| INT_noO − L | -0.0417 | [-0.1111; 0.0201] | 0.4871 | [-0.0213; 1.4865] |
| INT_noG − L | -0.0023 | [-0.0548; 0.0525] | 0.0261 | [-0.0250; 0.1006] |
| INT_noV − L | -0.0355 | [-0.1026; 0.0278] | 0.4942 | [-0.0161; 1.4940] |
| L_entropy − L | -0.0100 | [-0.0602; 0.0455] | 0.0010 | [-0.0215; 0.0264] |
| L_margin − L | -0.0131 | [-0.0502; 0.0278] | 0.0052 | [-0.0103; 0.0228] |
| L_a2 − L | -0.0108 | [-0.0455; 0.0255] | -0.0001 | [-0.0129; 0.0135] |
| L_cosam − L | -0.0185 | [-0.0718; 0.0363] | -0.0071 | [-0.0281; 0.0137] |
| L_cancel − L | -0.0262 | [-0.0671; 0.0131] | 0.0064 | [-0.0060; 0.0190] |
| ELO − EL | 0.0015 | [-0.0386; 0.0409] | -0.0004 | [-0.0119; 0.0129] |
| ELG − EL | -0.0039 | [-0.0417; 0.0316] | 0.0037 | [-0.0042; 0.0121] |
| EALL − EL | -0.0054 | [-0.0563; 0.0432] | 0.0036 | [-0.0116; 0.0199] |
| L_provenance − L | -0.0015 | [-0.0610; 0.0571] | 0.0048 | [-0.0174; 0.0294] |
| ALL_provenance − L | -0.0154 | [-0.0949; 0.0586] | 0.4927 | [-0.0222; 1.4946] |
| INT − ALL | -0.0193 | [-0.0525; 0.0108] | 0.0173 | [-0.0084; 0.0562] |

Положительная ΔAUROC и отрицательная Δlogloss означают улучшение относительно указанного baseline. CI — 2000 paired class-stratified resamples фиксированных family OOF; он не включает неопределённость переобучения, общие CV training sets и исторический выбор метода. Comparisons pointwise; лучший head или положительный interval не являются подтверждённым победителем среди 20 конфигураций.

## Length и provenance sensitivity

| Length quintile | Nonrobust / robust семьи | >=3 каждого класса |
|---|---:|---|
| 0 | [12, 3] | True |
| 1 | [6, 8] | True |
| 2 | [5, 9] | True |
| 3 | [7, 7] | True |
| 4 | [6, 9] | True |

Edges выбраны по pooled family mean logG без labels. Сравнения scalar means внутри bins показаны только при >=3 семей каждого класса. Полные class×collector×limit case/family tables сохраняют mixed families и category fractions; diagnostic provenance heads представлены выше. Недостаточный overlap исключает вывод, что сигнал отделён от сбора.

| Scalar | Descriptive residual robust−nonrobust | Семьи nonrobust / robust |
|---|---:|---|
| s01_entropy | 0.0046 | [36, 36] |
| s02_surprisal | 0.0023 | [36, 36] |
| s03_margin | -0.0271 | [36, 36] |
| s04_tail_mass | -0.0000 | [36, 36] |
| s05_entropy_sd | 0.0010 | [36, 36] |
| s06_entropy_slope | 0.0221 | [36, 36] |
| s07_entropy_late_early | 0.0045 | [36, 36] |
| s08_loga2 | -0.0046 | [36, 36] |
| s09_logm2 | -0.0056 | [36, 36] |
| s10_logr2 | -0.0016 | [36, 36] |
| s11_logh2 | -0.0023 | [36, 36] |
| s12_cosam | 0.0007 | [36, 36] |
| s13_cosra | 0.0013 | [36, 36] |
| s14_cosrm | 0.0011 | [36, 36] |
| s15_update_ratio | -0.0511 | [36, 36] |
| s16_branch_cancel | 0.0006 | [36, 36] |
| s17_cosrh | 0.0003 | [36, 36] |
| s18_R_mean_norm | 0.0023 | [36, 36] |
| s19_R_trace_var | 0.0041 | [36, 36] |
| s20_R_cancellation | 0.0003 | [36, 36] |
| s21_QR_cos | 0.0015 | [36, 36] |
| s22_RA_cos | 0.0002 | [36, 36] |
| s23_anchor_QG_cos | -0.0010 | [36, 36] |
| s24_sparse_adj_cos | 0.0019 | [36, 36] |

Residual — full-sample OLS scalar~фиксированный length matrix с intercept/pinv; только descriptive means, без adjusted p и причинного очищения. Missingness/counts/variant coverage находятся в result.json.

## Двенадцать сочетаний

| ID | Компоненты | Семьи nonrobust / robust | Статус |
|---|---|---:|---|
| p01 | s01_entropy, s03_margin | [36, 36] | descriptive; no p |
| p02 | s01_entropy, s02_surprisal | [36, 36] | descriptive; no p |
| p03 | s08_loga2, s09_logm2 | [36, 36] | descriptive; no p |
| p04 | s08_loga2, s12_cosam | [36, 36] | descriptive; no p |
| p05 | s11_logh2, s17_cosrh | [36, 36] | descriptive; no p |
| p06 | s05_entropy_sd, s07_entropy_late_early | [36, 36] | descriptive; no p |
| t01 | s01_entropy, s03_margin, s06_entropy_slope | [36, 36] | descriptive; no p |
| t02 | s08_loga2, s09_logm2, s12_cosam | [36, 36] | descriptive; no p |
| t03 | s18_R_mean_norm, s19_R_trace_var, s21_QR_cos | [36, 36] | descriptive; no p |
| q01 | s01_entropy, s02_surprisal, s03_margin, s06_entropy_slope | [36, 36] | descriptive; no p |
| q02 | s10_logr2, s08_loga2, s09_logm2, s12_cosam | [36, 36] | descriptive; no p |
| q03 | s05_entropy_sd, s07_entropy_late_early, s20_R_cancellation, s22_RA_cos | [36, 36] | descriptive; no p |

Pooled median sign regimes и centered raw products описаны для всех 12 заданных pairs/triples/quads. Они отличаются от train-z/clip[-3,3] predictor products; пороги не выбирались по labels. Family/case components и scatter records сохранены приватно. Group ablations удаляют группу, соответствующие scalar mains и все products с её operands.

## Ограничения и статус

Исторические assignment rule, paraphrase count, grading conditions, response identity/overlap и label timestamp неизвестны. Alias модели не доказывает одинаковые условия исторической и нынешней оценки. Выбраны 36 robust и 36 из 101 nonrobust семей исходного пула 137; 15 из 432 canonical cases отсутствуют. Неравная variant coverage, accepted-EOS selection, collector versions и limits могут смешиваться с меткой. CSV text расходится с canonical inputs в 128 случаях; H5 проверялся по canonical input SHA, CSV/labels/splits не менялись.

Cosines используют energy>1e-12 для каждого вектора; unit projections — norm>1e-12. Near-zero projections не интерпретируются. Все file/manifest/payload hashes, finite/FP16/count/position checks, stored-phase energy identity и raw geometry consistency проверены. Stored collector phases исключают whitespace дополнительно к service mask; маски не подменялись.

Отсутствуют полный vocabulary logits, полная token-h trajectory, r/u vectors, Q/K/V, attention weights/отдельные heads, MLP gate/up, полная covariance и независимые stochastic repeats. Предсказательная связь не доказывает причинность. Нулевой/неубедительный результат не доказывает отсутствие связи; 72 семьи и CI ограничивают точность. Existing CV уже exploratory; fresh confirmation и перенос на 137 семей не установлены.

Независимая итоговая проверка подтвердила расчёты и ограниченные exploratory выводы; её замечание об интерпретации G-моделей раскрыто выше. Приватные данные и predictions не публикуются.

## Ресурсы

{"stage_seconds": {"extraction_checks": 660.9711542999867, "effects_maps": 10.08408730001247, "fits_controls_report": 92.42620060000627}, "total_execution_seconds": 763.4814422000054, "peak_rss_bytes": 863916032, "scratch_peak_bytes": 280771804, "units_completed": 1000, "fits_completed": 200}
