# Балансировка классов: Qwen, Olmo и GPT

Статус: **PRE готов; обучений и learned forward — 0**. Требуется новая независимая
PRE-рецензия и root gate. Предыдущие v1 и неподписанный Qwen-v2 сохранены неизменными.

Новые сети получают только `log1p(len(raw Unicode problem))`. Qwen: 12 строк,
12 групп (False4/True8); Olmo: 9/9 (2/7); GPT: 37/19 (9/28), разные effort
сохраняют индивидуальные метки. Тексты, метки и исправленные folds взяты из v1.

Базовый вес строки `b_i` уравнивает суммарный вес семейства. На текущем train:
`W_c = sum(b_i | label=c)`, `a_c = sum(b_i)/(2*W_c)`, loss-вес `u_i=b_i*a_label`.
Каждый класс получает половину веса BCE; это равная масса objective, а не равные
фактические нормы градиентов. Отсутствие класса останавливает fit. Нормировка длины
сохраняет train-only базовые семейные веса `b_i`. Общий LR не меняется по классам.
В смешанных GPT-группах после class factors общий вес группы может различаться.

Qwen: 13 вариантов — linear/MLP2/4, decay0,01/0,1,100/500эпох,LR0,03 с тремя
фиксированными seed; тринадцатый — прежняя архитектура/LR/decay/эпохи/single-seed,
но с новым balanced loss. GPT: прежняя сетка 12 вариантов, один seed и balanced loss.
Olmo: фиксированная MLP2/LR0,01/decay0,01/100эпох, описательная двухчастная OOF.
AdamW decay включает bias, как раньше. Нет подбора seed или остановки по кривым.

Основной критерий inner выбора — family-weighted BA, затем class-balanced inner
logloss и сложность. Validation class counts нужны только для метрик; train weights
и scaler их не получают. Обычная row accuracy, BA и logloss также будут показаны.
Все full-data-CV choices фиксируются до новых outer-прогнозов, затем refit на всех
размеченных строках. Просмотренные ранее outer folds дают исследовательский результат,
не независимое подтверждение; row accuracy может снизиться при улучшении BA.
Все inner probabilities, component/fold ID, кривые train/inner-validation и class
factors сохраняются приватно. Фиксированная граница эпох не доказывает плато.

DeepSeek full428 уже имеет 36 True и 36 False семейств с одинаковым суммарным весом;
дополнительные class factors оба1. Его пять payload-файлов сохраняются побайтно,
нового fit/GPU/forward нет. Строки213True/215False не меняют равенство family objective.
Skywork — label-blind SHA256-монетка с фиксированным seed20261006; legacy2/3args,
порядок и batching детерминированы. Ровно половина True в конечной пачке не обещается.

Один CPU-поток; новый hard watchdog600с search/1200с вся серия, якорь только при
protected launch. Верхняя граница460component fits/127200эпох, оценка несколько минут
по v1, не измеренное время нового опыта. GPU/загрузок/Git/публикации нет; при сбое
нет автоматического повтора. После серии нужна другая свежая независимая POST-рецензия.

[Точный PRE](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2/pre-packet.json),
[проверка баланса DeepSeek](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2/deepseek-balance-check.json).
Код: [признак и веса](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_features.py),
[сети](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_predictor.py),
[серия](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_experiment.py),
[метрики/монетка](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2__support.py).
