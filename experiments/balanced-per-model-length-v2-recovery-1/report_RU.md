# Фактический результат: локально принят с ограничениями

Одна исправленная CPU-серия завершилась с exit0 за155,28с, stderr пустой.
Выполнены451component fit подбора/OOF и5полных refit, всего456fit/122400эпох.
Сохранены58OOF-строк, все внутренние component/ensemble probabilities, fold IDs,
параметры, class factors и кривые каждой эпохи. Исходники, данные и ZIP заморожены;
результат принят root после отдельной свежей POST-рецензии как разведочный опыт
с ограничениями, без подтверждения превосходства. Новый ZIP не отправлен;
браузерная загрузка остаётся заблокированной разрешениями безопасности.
Предыдущая попытка остановилась до fit,
её квитанция и исходники сохранены отдельно. GPU/скачиваний/Git-записей не было.

Новые сети используют один скаляр `log1p(len(raw Unicode problem))`. Scaler
считает mean/SD по базовым равным семейным весам только на train. Balanced BCE
добавляет training-only class factors, дающие каждому классу половину массы loss.
Inner selection максимизирует family-weighted BA, затем balanced logloss и
объявленные критерии простоты. Все full-data-CV choices зафиксированы до новых
outer-прогнозов. Target — исходный `is_robust`, а не correctness решения.

| Модель | Строк / split-групп | Row ACC | Row BA | Majority ACC / BA | Row logloss сеть / majority |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B |12/12|33,33%|31,25%|66,67%/50,00%|0,8588/0,6775|
| Olmo-3-7B-Think |9/9|77,78%|50,00%|77,78%/50,00%|0,8275/0,5351|
| gpt-oss-120b |37/19|56,76%|63,89%|75,68%/50,00%|0,8082/0,6011|
| Skywork-OR1-Math-7B |—|Нет новой оценки|—|—|Фиксированная SHA256-монетка|
| DeepSeek-R1-0528-Qwen3-8B |—|Нет новой оценки|—|—|Точный retained phase_Q full428|

Majority использует долю True с базовыми семейными весами только outer train;
порог0,5. Coin имеет ожидаемую accuracy50%, без гарантии точной доли в пачке.
Сопоставимые прежние row ACC/BA: Qwen50,00%/37,50%; Olmo77,78%/50,00%;
GPT70,27%/57,74%. В этой повторной проверке Qwen ухудшилась, Olmo не изменилась,
у GPT выросла BA при снижении обычной accuracy. Это описательное наблюдение на
уже просмотренных folds; улучшение на будущих задачах не установлено.

Независимая POST-проверка не подтвердила превосходства BA по paired conditional
интервалам. Все OOF-решения Olmo — True. Её **family-class-balanced logloss**
хуже train-majority на0,728133 (условный95% CI:0,428795–1,036543) и хуже
исторического v1 на0,423234 (0,055005–0,795859). Это именно balanced group
logloss по индивидуальным меткам, не row logloss и не family BA. Сравнения
условны на сохранённых прогнозах и не скорректированы на множественность.

| Модель | Group ACC / 95% CI | Group BA / 95% CI | Group logloss | Class-balanced group logloss |
|---|---:|---:|---:|---:|
| Qwen |33,33%;8,33–58,33%|31,25%;6,25–65,71%|0,8588|0,8578|
| Olmo |77,78%;44,44–100,00%|50,00%;50,00–50,00%|0,8275|1,6071|
| GPT |57,02%;35,96–76,32%|60,02%;37,84–80,68%|0,9675|1,0742|

Group majority ACC/BA: Qwen66,67%/50%, Olmo77,78%/50%, GPT64,04%/50%.
Равный вес группы относится к base weights и метрикам; после class factors
суммарные loss-веса групп могут различаться. В GPT сохраняются индивидуальные
метки разных effort, включая два mixed-label кластера; усилие не является признаком.
Числовые шаблоны — консервативные split-кластеры, а не доказанные original IDs.
Остаточные общие источники/семантические кластеры могут существовать.

Интервалы —2000bootstrap-повторов групп с фиксированными OOF. Для BA и balanced
logloss использованы1982/1782/2000двуклассовых повторов Qwen/Olmo/GPT. Они не
учитывают повторный просмотр folds, выбор метода, tuning/инициализацию, неизвестное
происхождение и множественные сравнения. Вырожденная Olmo BA не означает уверенность
в новой выборке. Единицы row и group показаны отдельно; разные модели не имеют
одного сопоставимого независимого теста.

| Итоговый full-refit | Конфигурация | Последний balanced train BCE | Δ BCE за последние20эпох |
|---|---|---:|---:|
| Qwen seed42 |MLP4,LR0,03,decay0,1,500эпох|0,350003|−0,001470|
| Qwen seed43 |То же|0,490288|−0,000683|
| Qwen seed44 |То же|0,406848|−0,001840|
| Olmo seed42 |MLP2,LR0,01,decay0,01,100эпох|0,559899|−0,033264|
| GPT seed42 |MLP4,LR0,01,decay0,01,100эпох|0,603273|−0,001277|

Qwen усредняет вероятности трёх заранее заданных seeds, всего39параметров; GPT13,
Olmo7. Full-refit использует все12/37/9размеченных строк, без финального holdout.
Qwen train ACC отдельных компонентов75–83,33%; это не измеренная train ACC
ансамбля и не оценка окончательного обобщения. Снижение BCE и конечные градиенты
показывают ход оптимизации; фиксированный cap и стабильная ACC не доказывают плато.
Balanced probabilities не являются автоматически откалиброванными вероятностями
для естественной доли классов. Для Olmo настройки фиксированы, OOF описательная.

DeepSeek не переобучался: его428строк/72семейства дают36/36классовых семейств
с равным суммарным весом; дополнительные class factors оба1. Его пять файлов
сохранены побайтно. Skywork — label-blind SHA256 с фиксированным seed20261006,
точными model_id/effort/raw UTF8 и length prefixes; seed не подбирался.

Проверены456train-only scaler/class-mass receipts и все8стадий выбора по сохранённым
внутренним probabilities:2730component probability cells. Это арифметическое
воспроизведение сохранённых данных, без дополнительного fit/learned forward.
Все inner probabilities доступны для новой независимой проверки выбора.

Main/Small содержат одинаковый payload; только Small добавляет пустой `small.txt`.
Чистый импорт, bool/порядок/batching/детерминизм и legacy2/3args проверены на
синтетических строках. Максимальное NumPy/PyTorch-расхождение1,81×10⁻⁷.
DeepSeek dispatch проверен заглушкой, нового backbone/forward нет. Это не проверка
remote container или загрузки; ранее браузерная загрузка была запрещена, обхода нет.
Полный Main пяти моделей нельзя прямо сравнивать с прежней Small-отправкой.

[Полные агрегированные метрики](C:/Dev/AIMO-Interpretability-Challenge-2026/experiments/balanced-per-model-length-v2-recovery-1/result.json).
Приватные [все epoch curves/inner probabilities/OOF](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2-recovery-1/diagnostics-private.json),
[full-refit curves/weights](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2-recovery-1/full-heads-private.json),
[арифметическая квитанция](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2-recovery-1/actual-verification-private.json),
[нейтральный POST](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2-recovery-1/post-packet.json).
Читаемый код и формула доступны в [README](C:/Dev/AIMO-Interpretability-Challenge-2026/experiments/balanced-per-model-length-v2-recovery-1/README_RU.md).

POST SHA `a074bf0f59612a9376bf78ae2fb7163edfdbc057c550ca9a32bd746d3e6494f2`.
Main SHA `c6634b7f2d978471431b0e9303cc0c2ff2be05e57fc8b4f1011b30c7eda406f4`.
Small SHA `f4785c998e80714cf266eb3a5d51b5388452712f68e481ebaae25a7896bfd9ab`.
Git `.git` read-only, approval never: коммит/ветка не созданы, публикации нет.
Приёмка: [отдельная квитанция](C:/Dev/AIMO-Interpretability-Challenge-2026/experiments/balanced-per-model-length-v2-recovery-1/accepted-receipt.json),
[свежая независимая рецензия](C:/Dev/AIMO-Interpretability-Challenge-2026/experiments/balanced-per-model-length-v2-recovery-1/final-independent-review.md).
Рассмотренные `result.json` и POST сохранены побайтно; их старые поля ожидания
приёмки являются историческим снимком. Текущее состояние записано в квитанции.
