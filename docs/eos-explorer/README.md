# Локальный обозреватель EOS

Сразу открыть уже исполненный локальный отчёт без запуска можно так:

```powershell
Start-Process (Resolve-Path data/eos-explorer/eos_explorer_ru.html)
```

Для повторного запуска используйте проверенное изолированное окружение, а не основной `.venv`:

```powershell
$py = '.runtime/eos-explorer-venv/Scripts/python.exe'
& $py tools/build_eos_explorer.py
& $py -m nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=120 data/eos-explorer/eos_explorer_ru.ipynb
& $py -m nbconvert --to html --output eos_explorer_ru.html data/eos-explorer/eos_explorer_ru.ipynb
```

Если окружения ещё нет, один раз выполните из корня репозитория:

```powershell
$envDir = '.runtime/eos-explorer-venv'
python -m venv $envDir
$py = "$envDir/Scripts/python.exe"
& $py -m pip install h5py numpy matplotlib nbformat nbclient nbconvert ipykernel
& $py -m ipykernel install --user --name eos-explorer --display-name 'Python (EOS Explorer)'
```

После последней команды в Jupyter выберите kernel `Python (EOS Explorer)`. Ноутбук читает только `data/eos-corpus/ready.csv` и пять выбранных HDF5; выбор ограниченных срезов не загружает корпус целиком. Артефакты в `data/eos-explorer/` игнорируются Git, поскольку их исполненный вид включает приватные идентификаторы и численные срезы.

[Полный каталог полей](feature_catalog.csv) описывает все поля 402 HDF5, их покрытие, форму, интерпретацию и ML-применение. [Карта сохранённых измерений](model_map.svg) показывает границу между полными скалярными траекториями, агрегатами и редкими векторными состояниями.

Не публикуйте HDF5, `ready.csv`, метки, условия, ответы, активации или исполненный HTML. `historical_robust` — историческая семейная метка; все варианты одного `family_id` должны быть в одной части разбиения.
