# Проверка отправки 964465 и направления меток

Проверено 2026-10-06 свежим независимым чтением данных, исходного кода, локальных архивов и Codabench UI. Обучение, применение обученного предиктора, GPU, скачивание моделей и повторная отправка не выполнялись.

**0,43 — общая Accuracy Small Model Track отправки 964465. Это не установленная точность DeepSeek. В проверенной локальной цепочке обучения и экспорта инверсии меток не найдено.**

## Действительный результат Codabench

В `My Submissions` у аккаунта `andrey_urakov` подтверждены ID 964465, файл `deepseek-phase-q-random-fallback-sm.zip`, дата 2026-10-06 15:35, статус Finished, Score 0.43. В `Results` строка этого же ID находится под Small Model Track: Accuracy 0.43, Coverage 1.0, Invalid predictions 0.0; в Main Track значения n/a.

Журнал ingestion этой отправки содержит:

| Модель | Примеров | Обученный предиктор | Случайный fallback |
|---|---:|---:|---:|
| Qwen/Qwen3.5-4B | 5 | 0 | 5 |
| Skywork/Skywork-OR1-Math-7B | 3 | 0 | 3 |
| allenai/Olmo-3-7B-Think | 3 | 0 | 3 |
| deepseek-ai/DeepSeek-R1-0528-Qwen3-8B | 3 | 3 | 0 |
| Всего по журналу | 14 | 3 | 11 |

Все три случая DeepSeek завершили сбор признаков с `Q_prefill_complete`; Q содержит 87, 56, 125 токенов. У остальных моделей явно указан `unsupported_random_coin`, seed `phase-q-random-fallback-v1-fixed-seed-20261006`. В ingestion errors видны предупреждение о `attn_factor` и загрузка 399/399 весов; traceback в показанном журнале отсутствует.

Официальный текущий scoring считает число совпавших валидных boolean-предсказаний, разделённое на общее число reference labels. Весов по моделям или семейной агрегации в опубликованном scorer нет. Следовательно, смешанный итог включает случайные ответы других моделей. Однако приватные scoring/prediction artifacts этой отправки не получены; точное число reference labels и numerator каждой модели непосредственно не прочитаны. Число 14 — подтверждённая сумма ingestion cases, а его тождество знаменателю приватного scorer остаётся выводом по публичному контракту.

**DeepSeek accuracy, число правильных DeepSeek-предсказаний, их сами boolean-значения и приватные истинные метки: UNKNOWN.** Нельзя заключить, что DeepSeek набрал менее 50%, из общего результата 0,43.

## Исходные метки и цель обучения

Проверена сохранённая первичная `.source-rows.json` из `aimo-interp/augmented-sample-math-agg`, revision `f972ced0705096f8d7ca7fac30825900b8b7fb6a`, модель `qwen3-8b:low`.

1. Все `model_is_robust` в исходных строках — настоящие JSON boolean. `prepare_paraphrase_tasks.py` проверяет тип, сохраняет boolean как `historic_label`; свежая проверка всех исходных строк и семейного mapping не нашла расхождений.
2. `prepare_balanced_collection.py` берёт семьи с `historic_label == true` в `true_family_ids`, а `build_local_eos_corpus.py` записывает `historical_robust = family in positives`. Свежая проверка всех 428 строк `ready.csv` против mapping: совпали все 428; классы представлены строками строго `True`/`False`, без небезопасного `bool('False')`.
3. В ready CSV 213 строк True и 215 False; 72 семьи: 36 True и 36 False. Текущий SHA256 ready CSV совпадает с hash в подготовке фактического обучения: `4f3f23ef9dc87f717cc63f14431a358b6209918fbe6c384d11428e05ec5fc55b`.
4. Проверенный snapshot `phase_q_submission.py` восстанавливает порядок из frozen rows, добавляет два случая и передаёт все 428 индексов в `historic._fit`. ID-порядок в завершённой fit receipt совпадает с ready CSV и сохранёнными семейными метками freeze.
5. В snapshot `length_removed_predictor.labels` цель равна `int(historical_robust == 'True')`. В snapshot `phase_summary_predictor._fit`: `y = labels(tr)`, `ty = torch.tensor(y, dtype=torch.float32)`, затем `binary_cross_entropy_with_logits(logits, by)`. Ни вычитания из 1, ни отрицания boolean в этом пути нет. Проверены SHA256 всех 11 Python-файлов fit snapshot против замороженного code packet — все совпали.

Это проверка фактического сохранённого кода и данных; новые tensor-цели и новые обученные прогнозы не вычислялись.

## Экспорт и выходной контракт

`phase_q_submission.export` переносит `checkpoint['model']` в NPZ без смены знака. `phase_predictor.Predictor.probability` возвращает `sigmoid(logit)`. Исходный `solution.are_robust` возвращает `bool(probability >= .5)`. Это вероятность исторического класса True и прямой порог для True.

Свежая побайтовая проверка локальных predecessor ZIP и random-fallback ZIP подтвердила неизменность `phase_features.py`, `phase_predictor.py`, `small.txt` и `artifacts/full-data.npz`. Все члены random-fallback ZIP совпадают с сохранённой папкой `solutions/deepseek-phase-q-random-fallback`.

Дополнительно свежим чтением CPU-checkpoint без создания модели и без forward проверено: все 10 тензоров весов `fit/best.pt` точно равны весам локального random-fallback NPZ; все четыре массива scaler точно равны `fit/transform.npz`. Смена знака или класса при этом экспорте исключена в проверенном локальном артефакте.

SHA256 локального random-fallback ZIP: `943b2dd9d5734c1e6e8e491d1ed313eae2bc3df562fb29900ef58bbc38aa4cfb`. **SHA256 реально загруженного файла 964465 не проверен.** Его имя сокращено иначе; одинаковое имя/сходный журнал не доказывают тождество байтов. Метод и seed в действительном ingestion совпадают с локальной random-fallback реализацией, но remote submission artifact не прочитан.

Текущий [официальный README](https://github.com/aimo-interp/getting-started#what-your-method-does) определяет `True` как robust, `False` как not robust. [Официальный scorer](https://github.com/aimo-interp/getting-started/blob/main/components/scoring_program/scoring.py) сравнивает предсказание с label напрямую; инверсии в публичном контракте нет. Действующая приватная версия scorer побайтово не установлена.

Исторические метки перенесены как есть, но это историческая семейная устойчивость для старого источника. Совпадение определения с новыми приватными labels не установлено; семантический сдвиг или ошибка обобщения не являются обнаруженной инверсией. Сохранённый README `train-main-v2` задаёт конкретно `is_robust = true iff max_drop <= 0.10`, `is_robust = false iff max_drop >= 0.25`; промежуточные значения получают null. Первичные исторические строки содержат native boolean `model_is_robust`, но точное правило построения этих исторических boolean в проверенных материалах не установлено. Поэтому различие критериев здесь не объявляется подтверждённым фактом.

## Ограничения и свидетельства

Ссылки на Submission File, prediction output и scoring output показаны в UI. Их загрузка не выполнялась: сохранён предшествующий блокер доступа к artifact downloads, без обхода браузерного запрета через CLI/API/private fetch. Нужно получить именно файлы 964465 через разрешённый пользователю путь, чтобы проверить remote ZIP и разделить правильные ответы по моделям.

Приватные свидетельства находятся в `.runtime/deepseek-964465-audit/`: `label-chain-local-receipt.json`, `964465-ingestion-browser-state.txt`, `964465-results-browser-state.txt`, `964465-errors-browser-state.txt` и снимки. Исходные задания, сырые активации и частные labels в этот отчёт не включены.

Результат проверки: обнаруженной технической инверсии нет; точность DeepSeek и причина общего 0,43 остаются неустановленными. Переворот выхода или переобучение на основании этого общего score не обоснованы.
