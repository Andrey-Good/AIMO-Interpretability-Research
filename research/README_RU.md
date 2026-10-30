# Читаемые серии опытов

`masked_mlp.py` показывает научный ход одной серии: параметры `Config`, признаки
`features`, обычная сеть `Head(nn.Module)`, `loss`, `predict`, `metrics`, `evaluate`
и `run`. В `run` видны batch → признаки → logits → loss → backward → optimizer.step,
validation, выбор лучшего checkpoint и остановка. В `evaluate` и `metrics` видны
вероятности, row LL/ACC и усреднение вероятностей внутри семей. Для новой серии
скопируйте файл и измените метод и параметры. Реестра и базового Experiment нет.
Прежний `python -m research.experiment` продолжает работать.

`_support.py` обслуживает проверки разбиения и конечности, копирование весов,
provenance, журнал, сериализацию/reload и сохранение. Там же находятся CLI,
искусственные данные, загрузка файлов, сборка батчей и перенос на устройство.
Цикл обучения и научная математика находятся в recipe. Батч содержит:

- `tensors["attention"]`, `tensors["mlp"]`: `[B,T,L,D]` в заданном порядке слоёв;
- `mask`, `prompt_mask`, `generated_mask`: boolean `[B,T]`, padding всегда false;
- отдельные `y: [B]`, `ids`, `families`.

Пример усредняет все наблюдённые токены отдельно по слоям и каналам, соединяет
attention/MLP и подаёт результат в Linear → Tanh → Linear. Метки не входят в
`features`. Loss имеет равный вес строк. Validation выбирает checkpoint по row LL;
семейные метрики отдельно усредняют вероятности, затем дают каждой семье равный вес.
AdamW, отсутствие scheduler/нормировки, порог, критерий checkpoint и политика остановки
видны в самом recipe; файловая и проверочная обвязка вынесена в `_support.py`.

Техническая проверка на искусственных данных, примерно пять секунд fitting на CPU:

```powershell
.venv/Scripts/python.exe -m research.masked_mlp --name my-smoke-001 --seconds 5
```

Она использует 32 искусственные семьи × 2 строки, фиксированные 24 train/8 validation
семей. Потолок времени проверяет работу цикла и сохранение; он не доказывает сходимость
или качество AIMO. Запуск predictor fit/evaluation выполняется после обязательной
проверки плана по AGENTS.md. Для каждого запуска выбирайте новый свободный `--name`:
существующие результаты никогда не перезаписываются.

Реальные входы подключаются явно; `train-ids.json` и `validation-ids.json` — JSON-массивы
точных task ID. Разбиение пользователь задаёт заранее; `split_group_id` не должен
пересекаться. Например:

```powershell
.venv/Scripts/python.exe -m research.masked_mlp --name my-explicit-series --seconds 5 `
  --data-root A:/Datasets/AIMO/deepseek-normal-tokenizer-62-20261016 `
  --train-ids .runtime/my-series/train-ids.json --validation-ids .runtime/my-series/validation-ids.json `
  --token-start 0 --token-stop 64
```

Это тоже только технический режим. Для научного опыта задайте согласованный `Config`
с `technical_smoke=False` и достаточным бюджетом, вызовите `run(config, train, validation)`
из собственного recipe. Остановка по плато validation сохраняет лучший checkpoint,
включая epoch0; исчерпание ресурса или max_epochs помечается `fit_complete=False`.
Размеры батчей и окна влияют на память; загрузчик не делает скрытой обрезки.
В показанной CLI-команде recipe явно фиксирует `fields=("attention", "mlp")`
и `layers=(0, 1)` именно в этом порядке: это блоки 0 и 1, а не hidden-state tuple.
Меняйте их в копии recipe; флагов для их неявной подмены нет.

Программная загрузка: `accepted_records(root, task_ids)` →
`load_activation_sample(item, fields=("attention", "mlp"), layers=(0, 1), token_start=0, token_stop=64)` →
`collate_activations(samples, device="cpu")`. Выбор фаз/слоёв/нормировки — часть recipe.
Текущий loader поддерживает только native safetensors формат. Он требует все шарды
выбранного record локально и проверяет SHA читаемых шардов. Он не объявляет весь
корпус скачанным и не пропускает отсутствующие задачи. Сохранённые опубликованные
метки используются без изменения; UNKNOWN совместимость протокола остаётся UNKNOWN.

Общий итог: `experiments/<name>/result.json`. Приватно в `.runtime/<name>/`:
точные исходники, веса, кривые, прогнозы и ID групп/разбиения/fold; после сохранения
предсказания загруженной головы должны буквально совпасть. Повторный ID запрещён.
