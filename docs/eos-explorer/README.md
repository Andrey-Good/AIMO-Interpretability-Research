# Локальный обозреватель EOS

Соберите локальные артефакты из корня репозитория:

```powershell
python tools/build_eos_explorer.py
python -m jupyter nbconvert --execute --to notebook --inplace data/eos-explorer/eos_explorer_ru.ipynb
python -m jupyter nbconvert --to html --output eos_explorer_ru.html data/eos-explorer/eos_explorer_ru.ipynb
```

Ноутбук читает только `data/eos-corpus/ready.csv` и пять выбранных HDF5; выбор ограниченных срезов не загружает корпус целиком. Нужны Python-пакеты `h5py`, `numpy`, `matplotlib`, `nbclient`, `nbformat` и Jupyter. Артефакты в `data/eos-explorer/` игнорируются Git, поскольку их исполненный вид включает приватные идентификаторы и численные срезы.

[Полный каталог полей](feature_catalog.csv) описывает все поля 402 HDF5, их покрытие, форму, интерпретацию и ML-применение. [Карта сохранённых измерений](model_map.svg) показывает границу между полными скалярными траекториями, агрегатами и редкими векторными состояниями.

Не публикуйте HDF5, `ready.csv`, метки, условия, ответы, активации или исполненный HTML. `historical_robust` — историческая семейная метка; все варианты одного `family_id` должны быть в одной части разбиения.
