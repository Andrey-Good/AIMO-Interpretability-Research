# Нейтральное поручение executor

Цель: исполнить `plan.md` и `test-registry.json` для локального accepted-EOS корпуса:
описательные различия всех полезных сохранённых групп, 24 предзаданных scalar tests,
семейная валидация fixed heads и 12 заданных взаимодействий. Направления эффектов неизвестны;
никакой желаемой точности, «лучшей» координаты или предпочтительного результата нет.

Ты GPT-6 Sol; один исполнитель ведёт этот эксперимент до завершения или конкретного блокера.
Не создавай помощников. Вход — 417 cases / 72 families (36/36), raw только 18/6 descriptive.
Прочитай plan/registry и definitions из data-context; старые эффектные таблицы не нужны.
Используй уже установленный локальный Python/runtime; CPU default, CUDA только в пределах caps.
Никаких Kaggle, collection, downloads, LLM extraction, изменений labels/splits/final test,
внешних публикаций, коммитов, raw/текстов/ID records в Git/ZIP и чужих dirty-file правок.

Сначала заморозь input hashes/IDs, provenance и существующие folds; реализуй простой streaming
extractor, family aggregation, fixed heads и metrics. Проверки до review — на синтетических
числах без predictor fitting; code-path dry run тоже не должен обучать модель.
Проверь finite/FP16/masks/reshape/counts и согласованность фаз, доступности и hash compatibility.
Кеш совместимых label-free summaries разрешено переиспользовать, если все definitions совпадают.

Work ledger имеет 1000 units. Первый этап строго 100 units: 58 code/protocol/fold setup +
extraction 42 case IDs, выбранных SHA256(`pilot-v1|case_id`) без labels. Pilot включён в итоговый
кеш. На этом checkpoint остановись, не выполняй статистические эффекты, реальные fits/evaluation.
Подготовь приватный нейтральный packet: code/settings/data hashes, provenance gaps, actual folds,
case IDs, schema/masks, synthetic checks, throughput/peak RAM/storage и measured completion forecast.
В packet не включать исторические scores, направления эффектов и выводы других участников.

После checkpoint координатор привлечёт нового Sol reviewer без истории для pre-run review.
Продолжение только после переданных пользователю замечаний и устранения существенных ошибок.
Далее тот же executor завершает extraction/checks, 24 tests, все descriptions/combos, 200 fits,
controls, OOF и отчёт в рамках registry. Не выбирать следующий head/term по увиденным scores.
При необходимости изменения метода сначала сообщи конкретный блокер/измеренную альтернативу.

Потолки: 8h execution walltime, 8 CPU threads, 12GiB RSS, 4GiB scratch; CUDA <=1 GPU-hour,
<=8GiB VRAM внутри общего 8h. При NaN/leakage/budget stop сохраняй полученное и точный остаток.
Результат: REPORT_RU.md/result.json, private OOF/folds/cache, coverage/ledger/deviations с явными
N, missingness, estimand и exploratory статусом. Затем отдельный новый Sol проверит фактический
результат без первой review history; не объявляй результат принятым до этой проверки.
