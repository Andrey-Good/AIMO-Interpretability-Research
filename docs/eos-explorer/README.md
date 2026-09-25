# EOS-корпус: с чего начать

Если вы впервые смотрите внутрь языковой модели, начните с [полного атласа признаков](feature_atlas.html): он показывает путь через 36 блоков Qwen3 и объясняет, какие последовательности, скаляры, сводки и редкие векторы могут быть входами предиктора. Внутри есть подробная [схема одного прохода](model_map.svg). После этого откройте локально исполненный учебный маршрут:

```powershell
Start-Process (Resolve-Path data/eos-explorer/eos_explorer_ru.html)
```

HTML находится под `data/`, поскольку содержит короткие выдержки из приватных задач и ответов, ID и численные срезы активаций. Он доступен только там, где уже лежит корпус `data/eos-corpus/`. Урок начинается с графического обзора всех видов данных. Затем один реальный случай показывает выбор токена, изменение состояния внутри блока, фазовые сводки и доступность векторов. Видимые ячейки короткие; детали чтения и построения рисунков вынесены в `tools/_eos_explorer_helpers.py`.

Основная страница — [атлас](feature_atlas.html): 22 смысловые строки, сгруппированные по виду измерения и месту в модели. Поиск и цветные фильтры помогают найти нужное семейство. [Старый технический каталог](feature_catalog.html) с [CSV-версией](feature_catalog.csv) сохранён как полная опись всех полей и служебных деталей; его 138 строк не следует считать 138 независимыми признаками. Первый [прототип на десять полей](feature_catalog_first10_prototype.html) сохранён только для истории работы. Атлас и схема пересоздаются командой `python tools/build_eos_feature_atlas.py` без доступа к приватным данным.

Чтобы изменить позицию, блок или канал, откройте `data/eos-explorer/eos_explorer_ru.ipynb` и поменяйте три явно подписанных числа в коротких ячейках. Для другого случая замените `case = guide.choose_example(ROOT)` на `case = guide.choose_case(ROOT, номер)`; номер — от 0 до 401. Для полного воспроизведения из корня репозитория:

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

Учебник выполняется на CPU, не загружает модель и не скачивает данные. Он читает один HDF5 за раз и только нужные ограниченные срезы; для обзора и выбора расширенного примера проверяет имена полей во всех 402 файлах. `historical_robust` — историческая семейная целевая метка, не входной признак; все варианты одного `family_id` следует держать в одном split. Не публикуйте исполненные notebook/HTML, `ready.csv`, HDF5, тексты задач, ответы или активации.
