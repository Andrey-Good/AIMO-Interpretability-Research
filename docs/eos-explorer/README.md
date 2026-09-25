# EOS-корпус: с чего начать

Если вы впервые смотрите внутрь языковой модели, начните с [полного атласа признаков](feature_atlas.html): он объясняет 29 групп численных измерений и отдельно 4 вида текстовых и токенных данных. Для каждой строки приведены форма, точка наблюдения, смысл, охват и ограничение. Справа открывается подробная [схема одного прохода](model_map.svg) через 36 блоков Qwen3. После этого откройте локально исполненный учебный маршрут:

```powershell
Start-Process (Resolve-Path data/eos-explorer/eos_explorer_ru.html)
```

HTML находится под `data/`, поскольку содержит короткие выдержки из приватных задач и ответов, ID и численные срезы активаций. Он доступен только там, где уже лежит корпус `data/eos-corpus/`. Урок начинается с графического обзора всех видов данных. Затем один реальный случай показывает выбор токена, изменение состояния внутри блока, фазовые сводки и доступность векторов. Видимые ячейки короткие; детали чтения и построения рисунков вынесены в `tools/_eos_explorer_helpers.py`.

Основная страница — [атлас](feature_atlas.html). Поиск и цветные фильтры помогают найти численное семейство; на телефоне каждая строка раскрывается карточкой с теми же восемью колонками. [Манифест группировки](grouping_manifest.json) сопоставляет каждый H5-набор, канал, поле манифеста и атрибут строке атласа либо явной причине исключения. [Технический каталог](feature_catalog.html) с [CSV-версией](feature_catalog.csv) остаётся приложением для просмотра отдельных полей; его 138 пунктов не являются 138 независимыми признаками. [Прототип первых десяти полей](feature_catalog_first10_prototype.html) сохранён как образец читательского описания. Атлас, манифест и схема пересоздаются командой `python tools/build_eos_feature_atlas.py` без доступа к приватным данным. Полная локальная проверка структуры всех 402 H5 запускается командой `& .runtime/eos-explorer-venv/Scripts/python.exe tools/check_eos_feature_atlas.py`.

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
