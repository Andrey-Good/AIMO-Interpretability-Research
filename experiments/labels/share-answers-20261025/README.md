# Выгрузка ответов DeepSeek для команды (25.10)

Код и описание пакета, который собирался в `.runtime\share-answers-20261025\out\` основной рабочей копии.
Сам пакет — ответы `*.jsonl.gz`, `problems.json`, `labels.csv` — это сырые данные. В Git его нет, он лежит только на этом компьютере.

- `export_answers.py` — все собранные ответы DeepSeek в gzipped JSONL, одна строка на генерацию.
- `export_problems.py` — `problems.json`: условие, золотой ответ, варианты возмущений, наши метки.
- `package-README.md` — описание пакета для получателей.
- `perturbation_rules_v3.md` — правила возмущений v3.

Скрипты рассчитаны на запуск из папки `.runtime\share-answers-20261025\` (читают соседние папки `.runtime`).
