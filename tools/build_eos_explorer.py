"""Build a local, offline Russian-language explorer for the EOS HDF5 corpus.

The generated notebook and its rendered HTML deliberately live below data/ (which
is ignored by Git): opening either artefact requires the private corpus locally.
This builder never copies task text, outputs, labels, or activation arrays into
the tracked documentation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from textwrap import dedent


COMMON_FIELDS = [
    ("anchor_positions", "измеренный массив", "int32 [3]", "402/402", "три позиции: последний токен вопроса; конец промпта; последний content-токен генерации", "Индексы якорей; -1 при отсутствии третьего.", "Координаты для anchors_h_fp16."),
    ("anchor_present", "измеренный массив", "uint8 [3]", "402/402", "Наличие каждого якоря (0/1).", "Не является маской полного ряда.", "Флаг качества/фильтр."),
    ("anchors_h_fp16", "измеренный массив", "uint16 [3, 36, 4096]", "402/402", "Три якорных h на всех 36 блоках, сохранены как native FP16 bits.", "Перед вычислением нужно просмотреть биты как little-endian float16; это только 3 позиции.", "Якорные признаки [3,36,4096]."),
    ("generated_ids", "измеренный массив", "int32 [G]", "402/402", "ID фактически выбранных токенов генерации.", "Без токенизатора это ID, не текст.", "Выравнивает массивы по позиции p."),
    ("generated_roles", "измеренный массив", "uint8 [G]", "402/402", "Роль токена: 1=R (reasoning), 2=A (answer), 3=service, 4=unknown.", "R/A надёжны лишь при phase_status=confirmed.", "Фазы и фильтр service."),
    ("service_mask", "измеренный массив", "uint8 [G]", "402/402", "1 для </think>-маркера или EOS, иначе 0.", "Не отмечает все пробельные токены.", "Исключение служебных позиций."),
    ("top_ids", "измеренный массив", "uint32 [G, 20]", "402/402", "ID 20 максимальных логитов перед выбором токена p; rank 0 — максимум.", "Это не полный словарь и не вероятность; ID не декодируются без того же токенизатора.", "Ранговые logit-признаки/стабильность top-k."),
    ("top_logits", "измеренный массив", "float32 [G, 20]", "402/402", "Те же 20 предтокенных логитов, упорядочены по убыванию.", "Нельзя восстановить logsumexp или распределение по всему словарю из top-20.", "Маржа top1-top2, траектория рангов."),
    ("output_metrics", "измеренный массив", "float32 [G, 4]", "402/402", "[logZ, entropy, logp(chosen), policy_logp(chosen)] перед выбором токена p.", "entropy и logZ считались по полному словарю при сборе; policy_logp=0 при greedy по контракту.", "Уверенность/энтропия по позициям."),
    ("prompt_ids", "измеренный массив", "int32 [P]", "402/402", "ID токенов отрендеренного chat-промпта.", "Требует исходный токенизатор для декодирования.", "Позиции и объединение с q_mask."),
    ("q_mask", "измеренный массив", "uint8 [P]", "402/402", "1 для токенов, полностью лежащих внутри текста вопроса по offset mapping.", "Шаблонные и частично пересекающиеся токены исключены.", "Агрегаты вопроса/Q."),
    ("prompt_geometry", "измеренный массив", "float32 [P, 36, 13]", "402/402", "13 скалярных геометрических каналов на каждом токене промпта и каждом блоке.", "Это все позиции, но только скаляры, не векторы h/r/a/u/m.", "Полные по токенам scalar-траектории промпта."),
    ("generated_geometry", "измеренный массив", "float32 [G, 36, 13]", "402/402", "13 скалярных каналов в post-token состоянии после подачи generated_ids[p].", "Не предтокенное представление для выбора p; service-строки сохранены, но обычно исключаются из агрегатов.", "Полные по токенам scalar-траектории генерации."),
    ("phase_geometry_n", "измеренный агрегат", "int64 [4]", "402/402", "Число content-строк для Q,R,A,G_unsegmented в таком порядке.", "При confirmed R/A заполнены, G_unsegmented пуст; иначе наоборот.", "Делитель для mean/m2."),
    ("phase_geometry_mean", "измеренный агрегат", "float32 [4, 468]", "402/402", "Среднее геометрии: 36 блоков × 13 каналов, flatten block-major.", "Не содержит временную последовательность.", "Компактный фазовый вход."),
    ("phase_geometry_m2", "измеренный агрегат", "float32 [4, 468]", "402/402", "Welford M2 (сумма квадратов отклонений), не дисперсия.", "variance=M2/(n-1) только при n>1.", "Фазовая вариативность."),
    ("phase_h_n", "измеренный агрегат", "int64 [4]", "402/402", "Число content-строк для фаз Q,R,A,G_unsegmented.", "Та же семантика фаз, что phase_geometry_n.", "Делитель для h-сводок."),
    ("phase_h_mean", "измеренный агрегат", "float32 [4, 147456]", "402/402", "Среднее h: 36 блоков × 4096 измерений, flatten block-major.", "Не полные токенные векторы; положение внутри фазы потеряно.", "Компактный фазовый вектор h."),
    ("phase_h_m2", "измеренный агрегат", "float32 [4, 147456]", "402/402", "Welford M2 для h по фазе.", "Для дисперсии нужен n>1; не смешивать семьи между split-ами.", "Фазовая вариативность h."),
    ("sparse_positions", "измеренный массив", "int32 [S], S≤32", "402/402", "Позиции content-токенов генерации: union first8, hash16, last8.", "S меняется из-за пересечений и коротких ответов.", "Выравнивание sparse_h_fp16."),
    ("sparse_selection_roles", "метаданные отбора", "uint8 [S]", "402/402", "Битовая маска: 1=first8, 2=hash16, 4=last8; суммы означают пересечение.", "Не модельная роль R/A.", "Стратификация по способу отбора."),
    ("sparse_h_fp16", "измеренный массив", "uint16 [S, 12, 4096]", "402/402", "h на 12 сохранённых слоях [2,5,…,35] для sparse позиций; native FP16 bits.", "Не все токены и не все 36 слоя; перед численным применением reinterpret float16.", "Редкие токенные h-признаки."),
]

RAW_FIELDS = [
    ("raw_q_positions", "измеренный массив", "int32 [Qraw], Qraw≤32", "18/402", "До 32 равномерно выбранных q_mask-позиций промпта.", "Только у raw_subset=True.", "Выравнивает raw_q_* поля."),
    ("raw_g_positions", "измеренный массив", "int32 [Graw], Graw≤96", "18/402", "Union first32, stable-hash32, last32 content-позиций генерации.", "Только у raw_subset=True; пересечения уменьшают размер.", "Выравнивает raw_g_* поля."),
]
for side, label, cap in (("q", "промпта", "Qraw"), ("g", "генерации", "Graw")):
    for component, meaning in (("h", "выход блока"), ("a", "выход self_attn.o_proj"), ("m", "выход mlp.down_proj")):
        RAW_FIELDS.append((f"raw_{side}_{component}_fp16", "измеренный массив", f"uint16 [{cap}, 36, 4096]", "18/402", f"{component} ({meaning}) на raw-позициях {label}, все 36 блоков; native FP16 bits.", "Не все позиции; r и u в raw не сохранены.", f"Редкие векторные входы {component}."))

GEOMETRY = [
    ("r2", "r·r", "квадрат нормы входного residual r"), ("a2", "a·a", "квадрат нормы attention-выхода a"),
    ("m2", "m·m", "квадрат нормы MLP-выхода m"), ("ra", "r·a", "скалярное произведение r и a"),
    ("rm", "r·m", "скалярное произведение r и m"), ("am", "a·m", "скалярное произведение a и m"),
    ("a_plus_m2", "(a+m)·(a+m)", "квадрат нормы суммы вкладов"), ("h2", "h·h", "квадрат нормы выхода блока h"),
    ("u2", "u·u", "квадрат нормы pre-MLP residual u"), ("ru", "r·u", "скалярное произведение r и u"),
    ("uh", "u·h", "скалярное произведение u и h"), ("rh", "r·h", "скалярное произведение r и h"),
    ("h_minus_r2", "(h-r)·(h-r)", "квадрат изменения блока"),
]


def markdown_cell(source: str) -> dict:
    clean = dedent(source).strip() + "\n"
    return {"cell_type": "markdown", "id": hashlib.sha256(clean.encode()).hexdigest()[:12], "metadata": {}, "source": clean}


def code_cell(source: str) -> dict:
    clean = dedent(source).strip() + "\n"
    return {"cell_type": "code", "id": hashlib.sha256(clean.encode()).hexdigest()[:12], "execution_count": None, "metadata": {}, "outputs": [], "source": clean}


def notebook(root: Path) -> dict:
    root_literal = json.dumps(str(root))
    cells = [
        markdown_cell("""
        # Локальный обозреватель EOS-измерений AIMO

        ## Цель
        Этот учебный маршрут открывает **ровно пять** реальных HDF5-случаев из локального корпуса, не загружая весь корпус и не печатая условие задачи или полный ответ. Он показывает фактические поля, небольшие численные срезы, предтокенные top-20 логиты, геометрию и границы покрытия состояний.

        **Важно.** `historical_robust` — историческая семейная метка в `ready.csv`, а не измерение модели и не доказательство причинности. Никогда не разносите варианты одного `family_id` между train/test.

        ## Настройка
        Нужны локальные `data/eos-corpus/ready.csv`, `cases/*.h5` и пакеты `h5py`, `numpy`, `matplotlib`. Весь маршрут CPU-only; он читает только метаданные пяти файлов и небольшие HDF5-срезы.
        """),
        code_cell(f"""
        from pathlib import Path
        import csv, json
        import h5py
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        ROOT = Path({root_literal})
        CORPUS = ROOT / "data" / "eos-corpus"
        assert (CORPUS / "ready.csv").exists(), f"Не найден {{CORPUS / 'ready.csv'}}"
        assert (CORPUS / "cases").is_dir(), f"Не найдена {{CORPUS / 'cases'}}"
        plt.rcParams.update({{"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False}})

        with (CORPUS / "ready.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 402, f"Ожидалось 402 ready-строки, получено {{len(rows)}}"
        print(f"Корпус: {{len(rows)}} случаев; HDF5 открываются только по требованию.")
        """),
        markdown_cell("""
        ## Шаг 1. Детерминированные пять превью

        Выбор сделан только по длине генерации: минимум, первый квартиль, медиана, третий квартиль и максимум. Это даёт разные длины, не используя метку, и открывает ровно пять HDF5 по умолчанию. Для предметного контекста выводятся первые 200 символов условия и ответа; полный приватный текст можно включить локальным параметром. Raw-покрытие объясняется ниже и доступно при явной смене `CASE_ID` на случай с `raw_subset=True`.
        """),
        code_cell("""
        def manifest_for(row):
            with h5py.File(CORPUS / row["h5_path"], "r") as h5:
                return json.loads(h5.attrs["manifest"])

        by_length = sorted(rows, key=lambda row: (int(row["generated_tokens"]), row["case_id"]))
        quintile_indices = [round(q * (len(by_length) - 1) / 4) for q in range(5)]
        selected = [by_length[i] for i in quintile_indices]
        manifests = {row["case_id"]: manifest_for(row) for row in selected}
        assert len(selected) == 5, "Ожидались пять разных случаев"

        SHOW_FULL_PRIVATE_TEXT = False  # локально: True печатает весь input_text и decoded_output
        def private_snippet(text, limit=200):
            text = text.replace("\\n", " ")
            return text if len(text) <= limit else text[:limit] + "…"

        for row in selected:
            manifest = manifests.setdefault(row["case_id"], manifest_for(row))
            print({
                "case_id": row["case_id"], "family_id": row["family_id"], "variant": row["variant_id"],
                "historical_robust": row["historical_robust"], "generated_tokens": int(row["generated_tokens"]),
                "raw_subset": manifest["raw_subset"], "phase_status": manifest["phase_status"],
                "h5": str(CORPUS / row["h5_path"]),
            })
            print("  problem[:200]:", private_snippet(manifest["input_text"]))
            print("  decoded_output[:200]:", private_snippet(manifest["decoded_output"]))
            if SHOW_FULL_PRIVATE_TEXT:
                print("  FULL problem:\\n", manifest["input_text"])
                print("  FULL decoded_output:\\n", manifest["decoded_output"])
        """),
        markdown_cell("""
        ## Шаг 2. Выбрать случай и увидеть реальные HDF5-поля

        Меняйте `CASE_INDEX` в диапазоне 0–4. Ниже читаются только имена, форма, dtype и короткие первые численные срезы: ни условие, ни декодированный ответ не выводятся.
        """),
        code_cell("""
        CASE_INDEX = 2       # параметр по умолчанию: 0..4
        CASE_ID = None       # необязательный параметр: любой case_id из ready.csv
        PREVIEW_VALUES = 6   # параметр: максимум чисел из одного поля
        assert 0 <= CASE_INDEX < len(selected)
        rows_by_id = {row["case_id"]: row for row in rows}
        case = rows_by_id[CASE_ID] if CASE_ID is not None else selected[CASE_INDEX]
        case_path = CORPUS / case["h5_path"]

        def bounded_preview(dataset, n=PREVIEW_VALUES):
            if dataset.size == 0:
                return []
            # один линейный срез вместо dataset[...] — не читаем большой массив
            index = [0] * dataset.ndim
            index[-1] = slice(0, min(n, dataset.shape[-1]))
            return np.asarray(dataset[tuple(index)]).reshape(-1).tolist()

        with h5py.File(case_path, "r") as h5:
            manifest = json.loads(h5.attrs["manifest"])
            print("Файл:", case_path)
            print("Манифест:", {k: manifest[k] for k in ("case_id", "model", "layers", "geometry_channels", "state_dtype", "state_encoding", "phase_status", "raw_subset")})
            for name in sorted(h5.keys()):
                ds = h5[name]
                print(f"{{name:24s}} shape={{tuple(ds.shape)!s:20s}} dtype={{str(ds.dtype):8s}} preview={{bounded_preview(ds)}}")
        """),
        markdown_cell("""
        ## Шаг 3. Временная шкала и top-20 логитов

        Для позиции `p` строка `top_logits[p]` и `output_metrics[p]` снята **до** выбора `generated_ids[p]`. Top-20 — только ранжированные кандидаты; полный вектор словаря не сохранён. Параметр `TOKEN_POSITION` выбирает токен, а `MAX_POINTS` ограничивает график длинного ответа.
        """),
        code_cell("""
        TOKEN_POSITION = 0  # параметр: 0..G-1
        MAX_POINTS = 600    # параметр: ограничение визуализации, не чтение всего массива
        with h5py.File(case_path, "r") as h5:
            G = h5["generated_ids"].shape[0]
            assert 0 <= TOKEN_POSITION < G
            top_ids = h5["top_ids"][TOKEN_POSITION, :]
            top_logits = h5["top_logits"][TOKEN_POSITION, :]
            metrics = h5["output_metrics"][TOKEN_POSITION, :]
            chosen = int(h5["generated_ids"][TOKEN_POSITION])
            print("p=", TOKEN_POSITION, "chosen_id=", chosen)
            print("output_metrics [logZ, entropy, logp(chosen), policy_logp(chosen)] =", metrics.tolist())
            print("rank | token_id | logit (pre-token)")
            for rank, (token_id, logit) in enumerate(zip(top_ids, top_logits), start=1):
                print(f"{{rank:>4}} | {{int(token_id):>8}} | {{float(logit): .6f}}")

            step = max(1, int(np.ceil(G / MAX_POINTS)))
            positions = np.arange(0, G, step)
            entropy = h5["output_metrics"][positions, 1]
            roles = h5["generated_roles"][positions]
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(positions, entropy, lw=0.9, color="#1f77b4", label="энтропия до выбора")
        for role, color, label in [(1, "#4daf4a", "R"), (2, "#e41a1c", "A"), (3, "#984ea3", "service"), (4, "#ff7f00", "unknown")]:
            hit = roles == role
            if hit.any(): ax.scatter(positions[hit], entropy[hit], s=6, color=color, label=label)
        ax.set(title="Предтокенная энтропия на ограниченной сетке", xlabel="позиция генерации p", ylabel="entropy (nats)")
        ax.legend(ncol=5, fontsize=8); ax.grid(alpha=.25); plt.show()
        """),
        markdown_cell("""
        ## Шаг 4. Геометрия и фазы

        Hook-точки исходного Qwen-блока: `r` — вход в `input_layernorm` (decoder residual); `a` — выход `self_attn.o_proj`; `u` — вход в `post_attention_layernorm` (residual после attention); `m` — выход `mlp.down_proj`; `h` — выход блока. Каналы — скалярные произведения этих реальных захватов; `generated_geometry[p]` относится к посттокенному проходу после подачи выбранного токена p.

        Фазы: Q — токены вопроса по `q_mask`; R/A — до/после единственного `</think>` без самого маркера; `service` — маркер/EOS; если маркер отсутствует или неоднозначен, R/A не интерпретируются, а content идёт в `G_unsegmented`.
        """),
        code_cell("""
        LAYER_INDEX = 0       # параметр: индекс блока 0..35
        CHANNEL_INDEX = 12    # параметр: 0..12, h_minus_r2 по умолчанию
        CHANNELS = ["r2","a2","m2","ra","rm","am","a_plus_m2","h2","u2","ru","uh","rh","h_minus_r2"]
        assert 0 <= LAYER_INDEX < 36 and 0 <= CHANNEL_INDEX < len(CHANNELS)
        with h5py.File(case_path, "r") as h5:
            G = h5["generated_geometry"].shape[0]
            step = max(1, int(np.ceil(G / MAX_POINTS)))
            pos = np.arange(0, G, step)
            values = h5["generated_geometry"][pos, LAYER_INDEX, CHANNEL_INDEX]
            phase_n = h5["phase_geometry_n"][:]
            phase_mean = h5["phase_geometry_mean"][:, LAYER_INDEX * 13 + CHANNEL_INDEX]
        print("phase_geometry_n [Q,R,A,G_unsegmented] =", phase_n.tolist())
        print("phase mean для блока/channel =", dict(zip(["Q","R","A","G_unsegmented"], phase_mean.tolist())))
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(pos, values, color="#2c7fb8", lw=.8)
        ax.set(title="Post-token geometry: блок " + str(LAYER_INDEX) + ", " + CHANNELS[CHANNEL_INDEX], xlabel="позиция генерации p", ylabel=CHANNELS[CHANNEL_INDEX])
        ax.grid(alpha=.25); plt.show()
        """),
        markdown_cell("""
        ## Шаг 5. Полное, sparse и raw покрытие состояний

        Полные векторные состояния не сохранены для всех токенов. `prompt_geometry` и `generated_geometry` покрывают все токены, но лишь 13 скаляров на блок. `sparse_h_fp16` — h только на S≤32 content-позициях и 12 слоях. Raw-вектора `h/a/m` есть лишь в 18 архивах на ограниченном наборе позиций и всех 36 слоях. Для FP16 используется reinterpretation исходных `uint16` битов, а не численное приведение uint16.
        """),
        code_cell("""
        with h5py.File(case_path, "r") as h5:
            sparse_pos = h5["sparse_positions"][:]
            sparse_roles = h5["sparse_selection_roles"][:]
            G = h5["generated_ids"].shape[0]
            print("Сохранённые sparse позиции:", len(sparse_pos), "из", G, "; слои [2,5,...,35].")
            print("Первые роли отбора (бит 1=first8, 2=hash16, 4=last8):", list(zip(sparse_pos[:12].tolist(), sparse_roles[:12].tolist())))
            if "raw_g_h_fp16" in h5:
                raw = h5["raw_g_h_fp16"]
                raw_values = raw[0, 0, :6].view("<f2").astype(np.float32)
                print("Raw доступен:", raw.shape, "; пример raw_g_h_fp16[0,0,:6] после float16 reinterpretation:", raw_values.tolist())
            else:
                print("Raw-вектора отсутствуют: это нормально, raw_subset=False.")

        # 3=all-token, 2=aggregate, 1=limited/selected, 0=not saved.
        # A scalar trajectory and a selected vector must never share the "all tokens" cell.
        coverage = np.array([[3, 2, 0, 3], [0, 2, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]])
        fig, ax = plt.subplots(figsize=(8.5, 2.6))
        ax.imshow(coverage, cmap=ListedColormap(["#eceff1", "#ffd79a", "#b9d9ee", "#b9e4c9"]), vmin=0, vmax=3, aspect="auto")
        ax.set(yticks=range(4), yticklabels=["geometry scalars", "h", "raw h/a/m (18 H5)", "r/u vectors"], xticks=range(4), xticklabels=["все P/G токены", "агрегаты фаз", "выбранные позиции", "все 36 блоков"])
        ax.set_title("Карта покрытия: зелёное=all-token, синее=агрегат, оранжевое=ограниченно")
        labels = np.array([["all", "aggregate", "нет", "all"], ["нет", "aggregate", "sparse≤32", "anchors/raw"], ["нет", "нет", "raw", "raw"], ["нет", "нет", "нет", "нет"]])
        for y in range(4):
            for x in range(4): ax.text(x, y, labels[y, x], ha="center", va="center", fontsize=8)
        fig.text(.5, -.06, "h: sparse только ≤32 позициях и 12 слоях; all-36 h есть лишь в 3 anchors и raw subset. raw h/a/m: 18/402 H5.", ha="center", fontsize=8)
        plt.show()
        """),
        markdown_cell("""
        ## Проверки и дальнейшая работа

        Ноутбук проверяет наличие 402 строк и пяти разных файлов; каждое чтение большого поля ограничено срезом. Полный каталог: `docs/eos-explorer/feature_catalog.csv`; схема: `docs/eos-explorer/model_map.svg`. Для ML: входы строят только из измеренных массивов/агрегатов, а `historical_robust` используют как целевую историческую метку из `ready.csv`, сохраняя `family_id` целиком в split-е.
        """),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3"}}, "nbformat": 4, "nbformat_minor": 5}


def catalog_rows() -> list[dict]:
    rows = []
    for name, kind, shape, coverage, meaning, limitations, ml in COMMON_FIELDS + RAW_FIELDS:
        cadence = {
            "anchor_positions": "3 фиксированных якоря × все 36 blocks", "anchor_present": "3 фиксированных якоря", "anchors_h_fp16": "3 фиксированных якоря × 36 blocks",
            "generated_ids": "все G позиций генерации", "generated_roles": "все G позиций генерации", "service_mask": "все G позиций генерации",
            "top_ids": "все G позиций × rank 1..20", "top_logits": "все G позиций × rank 1..20", "output_metrics": "все G позиций × 4 metric",
            "prompt_ids": "все P позиций prompt", "q_mask": "все P позиций prompt", "prompt_geometry": "все P позиций × 36 blocks × 13 channels",
            "generated_geometry": "все G позиций × 36 blocks × 13 channels", "phase_geometry_n": "4 фазы на case", "phase_geometry_mean": "4 фазы × 36 blocks × 13 channels",
            "phase_geometry_m2": "4 фазы × 36 blocks × 13 channels", "phase_h_n": "4 фазы на case", "phase_h_mean": "4 фазы × 36 blocks × 4096 dims",
            "phase_h_m2": "4 фазы × 36 blocks × 4096 dims", "sparse_positions": "S≤32 selected G positions", "sparse_selection_roles": "S≤32 selected G positions",
            "sparse_h_fp16": "S≤32 positions × 12 saved layers × 4096 dims", "raw_q_positions": "Qraw≤32 selected P positions", "raw_g_positions": "Graw≤96 selected G positions",
        }.get(name, "raw selected positions × 36 blocks × 4096 dims")
        rows.append({"field": name, "category": kind, "dtype_shape": shape, "coverage": coverage, "cadence": cadence, "interpretation": meaning, "limitations": limitations, "ml_input": ml})
    rows += [
        {"field": "manifest (HDF5 attr)", "category": "metadata", "dtype_shape": "JSON", "coverage": "402/402", "cadence": "per case", "interpretation": "Версия, case/family/variant ID, модель, слои, кодировка, фазы и параметры сбора.", "limitations": "Содержит приватные input_text/rendered_prompt/decoded_output: не экспортировать.", "ml_input": "Проверка совместимости и provenance, не числовой вход."},
        {"field": "payload (HDF5 attr)", "category": "metadata", "dtype_shape": "JSON", "coverage": "402/402", "cadence": "per case", "interpretation": "Форма, dtype и SHA-256 каждого dataset.", "limitations": "Не измерение модели.", "ml_input": "Целостность."},
    ]
    rows += [
        {"field": "geometry channel: " + name, "category": "measured subdimension", "dtype_shape": "float32 scalar", "coverage": "prompt/generated: 402/402", "cadence": "каждый token × 36 blocks", "interpretation": formula + "; " + meaning, "limitations": "Скаляр; не восстанавливает векторы r/a/u/m/h.", "ml_input": "Траектория, phase mean/M2."}
        for name, formula, meaning in GEOMETRY
    ]
    rows += [
        {"field": f"top_logits rank {rank}", "category": "measured subdimension", "dtype_shape": "float32 scalar at top_logits[:, rank-1]", "coverage": "402/402", "cadence": "каждая generated position", "interpretation": f"{rank}-й по убыванию предтокенный logit; rank 1 — максимальный.", "limitations": "Только top-20, не полный словарь и не вероятность.", "ml_input": "Маржи, ранговые траектории."}
        for rank in range(1, 21)
    ]
    rows += [
        {"field": "state location: r", "category": "measured location", "dtype_shape": "vector during collection; scalar geometry only persisted", "coverage": "geometry 402/402", "cadence": "все P/G tokens × 36 blocks", "interpretation": "Вход block.input_layernorm: decoder residual.", "limitations": "Вектор r не сохранён.", "ml_input": "Только 13 geometry channels."},
        {"field": "state location: a", "category": "measured location", "dtype_shape": "vector; raw uint16 [*,36,4096] where present", "coverage": "geometry 402/402; raw 18/402", "cadence": "all-token scalar / selected raw vector", "interpretation": "Выход self_attn.o_proj.", "limitations": "Полный токенный вектор a не сохранён.", "ml_input": "Geometry или raw a."},
        {"field": "state location: u", "category": "measured location", "dtype_shape": "vector during collection; scalar geometry only persisted", "coverage": "geometry 402/402", "cadence": "все P/G tokens × 36 blocks", "interpretation": "Вход post_attention_layernorm: residual после attention.", "limitations": "Вектор u не сохранён.", "ml_input": "Только 13 geometry channels."},
        {"field": "state location: m", "category": "measured location", "dtype_shape": "vector; raw uint16 [*,36,4096] where present", "coverage": "geometry 402/402; raw 18/402", "cadence": "all-token scalar / selected raw vector", "interpretation": "Выход mlp.down_proj.", "limitations": "Полный токенный вектор m не сохранён.", "ml_input": "Geometry или raw m."},
        {"field": "state location: h", "category": "measured location", "dtype_shape": "vector / sparse uint16 / phase aggregates", "coverage": "aggregate 402/402; sparse 402/402; raw 18/402", "cadence": "фазы / ≤32 selected / raw selected", "interpretation": "Выход decoder block.", "limitations": "Не существует all-token h archive.", "ml_input": "phase_h, sparse_h, anchors_h, raw h."},
    ]
    rows += [
        {"field": "phase: Q", "category": "derived grouping", "dtype_shape": "n/mean/M2", "coverage": "402/402", "cadence": "q_mask positions", "interpretation": "Токены вопроса, полностью находящиеся в user-text.", "limitations": "Не весь rendered prompt.", "ml_input": "Фазовый вход."},
        {"field": "phase: R", "category": "derived grouping", "dtype_shape": "n/mean/M2", "coverage": "только confirmed", "cadence": "content generated positions", "interpretation": "До единственного </think>.", "limitations": "Не использовать как R при phase_status!=confirmed.", "ml_input": "Фазовый вход."},
        {"field": "phase: A", "category": "derived grouping", "dtype_shape": "n/mean/M2", "coverage": "только confirmed", "cadence": "content generated positions", "interpretation": "После единственного </think>.", "limitations": "Маркер и EOS исключены.", "ml_input": "Фазовый вход."},
        {"field": "phase: G_unsegmented", "category": "derived grouping", "dtype_shape": "n/mean/M2", "coverage": "non-confirmed only", "cadence": "content generated positions", "interpretation": "Вся генерация, если </think> отсутствует/неоднозначен.", "limitations": "Не R и не A.", "ml_input": "Fallback вход."},
        {"field": "historical_robust (ready.csv)", "category": "target label", "dtype_shape": "bool-like CSV", "coverage": "402/402", "cadence": "per case/family", "interpretation": "Историческая семейная метка, не HDF5 измерение.", "limitations": "Не менять; split строго family-level; предсказание не доказывает причинность.", "ml_input": "Только y после family split."},
    ]
    return rows


def write_catalog(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = catalog_rows()
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "data" / "eos-explorer"
    out.mkdir(parents=True, exist_ok=True)
    nb_path = out / "eos_explorer_ru.ipynb"
    nb_path.write_text(json.dumps(notebook(root), ensure_ascii=False, indent=1), encoding="utf-8")
    write_catalog(root / "docs" / "eos-explorer" / "feature_catalog.csv")
    print(nb_path)
    print(root / "docs" / "eos-explorer" / "feature_catalog.csv")


if __name__ == "__main__":
    main()
