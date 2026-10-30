# Независимая PRE-проверка: APPROVE

Дата: 2026-10-06. Новый одноразовый рецензент, без истории чата и прежних заключений. Проверка ограничена новой веткой unsupported fallback, упаковкой и CPU-контрактом; обучение, learned inference, GPU и запись на сайте не выполнялись.

**Решение:** APPROVE для одного ограниченного нового запуска Small Model Track (36241) после передачи замечаний пользователю. Существенных ошибок, требующих изменения ZIP, не найдено. Это разрешение технической PRE-проверки, а не подтверждение удалённого исполнения или качества.

Проверенные идентичности:

- neutral-pre-review-packet.json SHA256: `b69faa73c0e651971e2b6995ec7c2bbfed654fa8a96082749c620097e1643463`.
- deepseek-phase-q-random-fallback-small.zip SHA256: `943b2dd9d5734c1e6e8e491d1ed313eae2bc3df562fb29900ef58bbc38aa4cfb`; 1,112,483 bytes.
- Предшествующий ZIP SHA256: `ec0afa86ab0ffe2efa2c07d7db039fb86974fb39e8af4f67cf81759434d8bfb2`.
- solution.py SHA256: `7484321700d698ea9e9da9bbf7adb43a78db6e742a7404feb1b576420ee2978c`.

Фактические ZIP и файлы проверены непосредственно. Все шесть членов совпадают с текущей папкой решения: solution.py, phase_features.py, phase_predictor.py, small.txt, artifacts/full-data.npz, artifacts/metadata.json. Дубликатов, лишних файлов и повреждений ZIP нет. phase_features.py, phase_predictor.py, small.txt и full-data.npz побайтово совпадают с предшествующим ZIP. AST are_robust после исключения единственной ветки `model_id != MODEL_ID` идентичен прежнему. Остальные изменения solution.py — импорт hashlib, новая функция coin, фиксированный seed, описание и имя метода в диагностике; metadata документирует новый вариант. Порог, состояние/веса, scaler, prompt/collector и настоящие DeepSeek fallback не изменены. Точный MODEL_ID и pinned revision совпадают с packet; актуальный README передаёт этот DeepSeek ID буквально.

Coin хеширует только domain, заранее записанный seed, model_id, reasoning_effort и точную строку задачи. Каждое поле кодируется UTF-8 с отдельным 8-byte unsigned big-endian префиксом длины; первый digest byte low bit превращается в Python bool. Нет доступа к labels/IDs, состояния PRNG, зависимости от порядка или батча, нормализации текста либо поиска seed в исполняемом коде. Seed в подготовительном скрипте определён до синтетических выходов; история выбора seed не может быть доказана одной статической проверкой, но в доступном нейтральном пакете и коде признаков подбора нет.

Независимые CPU-проверки на 133 синтетических строках прошли: длина/типы bool, повтор, обратный порядок, разбиение батча, дубликаты, пустой батч, Unicode/пустые строки и независимое length-delimited кодирование, включая неоднозначные при простой конкатенации поля. Unsupported путь не вызывает Predictor/load_offline/collect (они заменены запрещающими заглушками). DeepSeek deadline fallback вернул False. Наблюдаемые прежние CPU checks на 4096 fixture cases являются проверкой контракта, не оценкой accuracy. Новое обучение не требуется.

NPZ содержит только mean/scale/cov_mean/cov_scale и именованные веса head; значения конечны, scales положительны. Это агрегированный артефакт, без задач, case/fold IDs, меток или активаций. Его byte identity сохраняет прежний checkpoint/scaler. В первой независимой проверке рецензент ошибочно предположил shape scaler [36,8192]; фактический [8192] соответствует broadcasting неизменного predictor. Исправлена только эта проверочная предпосылка; дефекта артефакта нет. Свидетельство: `.runtime/phase-q-random-fallback-v1/independent-pre-review-receipt.json`.

Актуальные [правила](https://aimo-interp.github.io/#rules) запрещают утечку и требуют документированных воспроизводимых ресурсов; явного запрета на label-blind deterministic coin не найдено. [Официальный контракт](https://github.com/aimo-interp/getting-started#what-your-method-does) требует один настоящий bool на задачу в исходном порядке. [Официальная локальная проверка](https://github.com/aimo-interp/getting-started#check-the-submission-locally) требует повторяемость и успешное исполнение в competition image. Последнее для нового ZIP здесь не проверено: импорт в локальной CPU-среде не доказывает Docker/cache/GPU/runtime compatibility. Бounded remote pilot должен проверить acceptance, coverage=1, invalid_predictions=0 и выполнение; до этого удалённые claims недопустимы. Окончательное решение организаторов о compliance этой политики не заменяется данной проверкой.

Замечания для передачи пользователю до запуска:

1. Для конкретной строки coin детерминирован: это воспроизводимая псевдослучайная эвристика, а не новый независимый draw на каждом вызове. Дубликаты коррелированы. Нет гарантии ровно 50% True, 50% accuracy или улучшения finite hidden score. Синтетическая доля True — не качество.
2. Единица анализа — supplied problem–model–effort instance. Итоговый score смешивает DeepSeek learned, unsupported coin и настоящие False fallback. Отдельно показывать DeepSeek accuracy с denominator и coverage/invalid; новую общую accuracy нельзя интерпретировать как перенос обученного predictor. Сравнение с прежним опытом требует того же track/phase/набора/агрегации; веса и метод DeepSeek сохранены, удалённая численная идентичность не доказана.
3. Один новый pilot; никаких изменений seed по увиденным labels/scores, новых fit или расширения бюджета. После фактического завершения нужна другая свежая POST-проверка артефакта, параметров, результатов и допустимых выводов. Upload только разрешённым инструментом или пользователем; прежний security denial обходить нельзя.

Обязательных исправлений перед этим ограниченным pilot нет. История первоначального fit и все 428 случаев повторно не аудировались: сохранение прежнего payload подтверждено байтами, научное качество прежнего fit не переаттестовано.
