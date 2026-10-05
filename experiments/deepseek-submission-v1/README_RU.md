# Отправка сохранённого raw_h_mlp для DeepSeek

Задача — проверить на Codabench 16180 отдельную точность DeepSeek. Используется
Small Model Track. Пользователь разрешил отправку и допускает фиксированный False
для остальных моделей. Общий результат нескольких моделей не является оценкой
DeepSeek. Локальный GPU временно разрешён пользователем, но новая научная проверка
LLM/предиктора требует свежей независимой PRE-рецензии и сообщения замечаний.

Сборка использует десять уже существующих outer-refit raw_h_mlp из принятого
phase-summary-study-v1 (426 строк,72 семьи). Нового обучения, полного refit на426
или изменения меток/разбиений нет. Ансамбль усредняет десять вероятностей для
каждой входной задачи; порог0.5. Этот ансамбль не имеет своей OOF-оценки.
Историческое0.696759 — семейный OOF AUROC исходной процедуры, не accuracy.

Признаки: Q/R/A/G; 36 decoder block outputs до финальной norm; FP16 значения,
последовательные CPU FP32 средние и M2. Чат содержит только user problem,
add_generation_prompt=True; Q выбирается по полностью вложенным offsets.
Greedy decoding до EOS/исчерпания model context, без фиксированной обрезки
для признаков. Whitespace/close-think/EOS не входят в generated moments.
Для отсутствующего/неоднозначного close-think применяется G. Пустые фазы
становятся missing, затем FP64 signed-log, сохранённый train-only scaler,
missing→0, clipping±20. Counts и длины входят в14 ковариат.

Закреплены revision6e8885a6ff5c1dc5201574c8fd700323f23c25fa, tokenizer SHA,
FP16 и исходная YaRN compatibility policy с attention_factor1.0. Серверная
одно-GPU математика может отличаться от исходных двух T4. Каждый неизвестный
revision/tokenizer/config блокирует learned inference и записывает fallback.
Модели скачивать запрещено; загрузка только из offline cache.

3450 секунд от импорта solution.py разделяются между задачами текущей группы
по оставшемуся времени; остаётся150 секунд до внешнего3600-секундного лимита.
Вызовы разных model/effort групп разделяют общий deadline. Проверки времени
между forward не прерывают зависший kernel/load; внешний worker enforce3600.
Для non-EOS/prompt-limit/error/expired возвращается фиксированный False,
обученная голова к обрезанным моментам не применяется. Learned coverage и
причины fallback печатаются без текста задачи/активаций. Формальная boolean
coverage может быть1.0 даже при нулевом learned coverage.

Скорость/полное EOS-покрытие сервера не измерены. Исходные EOS ответы имеют
разную длину, включая очень длинные; один час не гарантирует полноценного
применения модели. reasoning_effort принимается, но исходный prompt/greedy
режим неизменен, отдельной калибровки effort нет.

CPU: веса после NPZ export побитово равны;20 сохранённых OOF probabilities
воспроизведены с max error5.96e-8. Clean-ZIP import, toy Q/R/A/G/whitespace/
EOS/marker, missing masks, deterministic ensemble, bool/order/fallback passed.
Локальный LLM и CUDA не запускались, полноценный Docker/сервер не проверены.
Локальный HF snapshot содержит config/tokenizer, базовых safetensors там нет.

ZIP42.24MB собирается строгим allowlist из15 файлов:4 entry/helper/marker,
metadata и10 NPZ голов. Данные/метки/OOF/сырые H5/промпты/ключи/base LLM/
окружения в ZIP отсутствуют. Артефакты приватно в ignored solution/artifacts;
ZIP/CPU receipts/PRE — в .runtime/deepseek-submission.

Официальный контракт: https://github.com/aimo-interp/getting-started/blob/main/README.md
Код в solutions/deepseek-phase-raw-h; CPU экспорт/проверка в scripts/export_deepseek_submission.py
и scripts/check_deepseek_submission_cpu.py. Отправка только после свежей PRE.
