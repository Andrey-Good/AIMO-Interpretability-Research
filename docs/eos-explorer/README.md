# EOS-корпус: с чего начать

Если вы впервые смотрите внутрь языковой модели, начните с [карты одного прохода](model_map.svg): токены промпта проходят через 36 блоков, затем логиты выбирают следующий токен. После этого откройте локально исполненный учебный маршрут:

```powershell
Start-Process (Resolve-Path data/eos-explorer/eos_explorer_ru.html)
```

HTML находится под `data/`, поскольку содержит короткие выдержки из приватных задач и ответов, ID и численные срезы активаций. Он доступен только там, где уже лежит корпус `data/eos-corpus/`. В учебнике пять разных случаев, одна подробно прослеженная позиция, график с фазами и масками, расшифровка `h/r/a/u/m` и объяснение пригодности данных для LSTM.

Для быстрого поиска откройте [полный интерактивный каталог](feature_catalog.html). Он имеет короткую входную таблицу по шести семействам и поиск по имени или смыслу. В нём описаны все 22 общих и 8 дополнительных HDF5-полей, каналы геометрии, ранги top-20, четыре метрики выхода, коды ролей, фазы и атрибуты манифеста. [CSV-версия](feature_catalog.csv) удобна для фильтрации в Excel; она не содержит приватных значений.

Чтобы изменить случай, позицию, блок или канал, откройте `data/eos-explorer/eos_explorer_ru.ipynb`, найдите ячейку «Управление» и перезапустите ячейки ниже. Для полного воспроизведения из корня репозитория:

```powershell
$py = '.runtime/eos-explorer-venv/Scripts/python.exe'
& $py tools/build_eos_explorer.py
& $py -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=180 data/eos-explorer/eos_explorer_ru.ipynb
& $py -m jupyter nbconvert --to html --output eos_explorer_ru.html data/eos-explorer/eos_explorer_ru.ipynb
```

Если окружения нет, подготовьте его один раз:

```powershell
python -m venv .runtime/eos-explorer-venv
$py = '.runtime/eos-explorer-venv/Scripts/python.exe'
& $py -m pip install h5py numpy matplotlib nbformat nbclient nbconvert ipykernel
```

Учебник выполняется на CPU, не загружает модель и не скачивает данные. Он читает один HDF5 за раз и только нужные ограниченные срезы; для выбора raw-примера проверяет имена полей во всех 402 файлах. `historical_robust` — историческая семейная целевая метка, не входной признак; все варианты одного `family_id` следует держать в одном split. Не публикуйте исполненные notebook/HTML, `ready.csv`, HDF5, тексты задач, ответы или активации.
