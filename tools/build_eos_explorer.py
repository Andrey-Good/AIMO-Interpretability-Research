"""Build a local, offline Russian-language explorer for the EOS HDF5 corpus.

The generated notebook and its rendered HTML deliberately live below data/ (which
is ignored by Git): opening either artefact requires the private corpus locally.
This builder never copies task text, outputs, labels, or activation arrays into
the tracked documentation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from _eos_tutorial import notebook as tutorial_notebook
from _eos_plain_catalog import describe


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
        {"field": "manifest_sha256 (HDF5 attr)", "category": "metadata", "dtype_shape": "64-char SHA-256 hex", "coverage": "402/402", "cadence": "per case", "interpretation": "Контрольный отпечаток JSON-манифеста.", "limitations": "Не измерение модели и не замена проверки payload.", "ml_input": "Целостность метаданных."},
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
        {"field": f"top_ids rank {rank}", "category": "measured subdimension", "dtype_shape": f"uint32 token ID at top_ids[:,{rank-1}]", "coverage": "402/402", "cadence": "каждая generated position", "interpretation": f"ID кандидата ранга {rank}, парен с top_logits[:,{rank-1}].", "limitations": "Без исходного токенизатора ID не является текстом; кандидаты за пределами top-20 отсутствуют.", "ml_input": "Анализ рангов, не целевая метка."}
        for rank in range(1, 21)
    ]
    rows += [
        {"field": f"output_metrics[{i}] {name}", "category": "measured subdimension", "dtype_shape": "float32 scalar", "coverage": "402/402", "cadence": "до каждого generated token", "interpretation": explanation, "limitations": caveat, "ml_input": "Предтокенный временной признак; не смешивать с post-token без выравнивания."}
        for i, name, explanation, caveat in (
            (0,"logZ","logsumexp всех логитов словаря; нормировщик для logp.","Не восстанавливается по одним top-20."),
            (1,"entropy","−Σ probability·log(probability) по полному словарю, nats.","Не бинарная уверенность и не ответ модели."),
            (2,"logp_chosen","logit выбранного ID минус logZ; exp(logp) — базовая вероятность.","При sampling не равна policy_logp."),
            (3,"policy_logp_chosen","log-вероятность в политике выбора; 0 при greedy, иначе softmax(logits/temperature).","Для greedy 0 не означает базовую вероятность 1."),
        )
    ]
    rows += [
        {"field": f"generated_roles code {code}", "category": "role code", "dtype_shape": "uint8", "coverage": "402/402", "cadence": "каждая G позиция", "interpretation": meaning, "limitations": "R/A допустимы только при manifest.phase_status=confirmed; service_mask и whitespace-фильтр фаз — не одно и то же.", "ml_input": "Маска/стратификация, не признак результата."}
        for code, meaning in ((1,"R: reasoning content до </think>."),(2,"A: answer content после </think>."),(3,"service: маркер </think> или EOS."),(4,"unknown: фаза не подтверждена."))
    ]
    rows += [
        {"field": f"anchor index {i} {name}", "category": "selected location", "dtype_shape": "uint16 [36,4096] native FP16 bits", "coverage": "402/402", "cadence": "одна позиция на случай", "interpretation": meaning, "limitations": "anchor_present=0 означает отсутствие; это не все позиции.", "ml_input": "Выбранный вектор h после reinterpretation FP16."}
        for i, name, meaning in ((0,"question_end","Последний q_mask-токен в промпте."),(1,"prompt_end","Последний токен промпта."),(2,"generation_end","Последний содержательный токен генерации."))
    ]
    rows += [
        {"field": f"sparse_selection_roles bit {bit}", "category": "selection code", "dtype_shape": "uint8 bit", "coverage": "402/402", "cadence": "до 32 выбранных G позиций", "interpretation": meaning, "limitations": "Биты складываются при пересечении; это причина отбора, не R/A роль.", "ml_input": "Учитывать механизм отбора."}
        for bit, meaning in ((1,"Первых 8 содержательных токенов."),(2,"16 по стабильному hash."),(4,"Последних 8 содержательных токенов."))
    ]
    manifest_attrs = {
        "format":"версия формата", "case_id":"идентификатор случая", "family_id":"семья вариантов; ключ разбиения", "variant_id":"вариант задачи",
        "input_sha256":"хеш текста задачи", "model":"идентификатор/спецификация модели", "max_new_tokens":"лимит генерации", "max_prompt_tokens":"лимит промпта",
        "do_sample":"greedy или sampling", "temperature":"температура выбора", "layers":"индексы 12 sparse-блоков", "geometry_channels":"число каналов = 13",
        "phase_status":"подтверждена ли граница R/A", "selection_seed":"seed отбора позиций", "selection_algorithm":"правило sparse-отбора",
        "collector_sha256":"хеш кода сборщика", "store_sha256":"хеш кода HDF5-хранилища", "raw_subset":"наличие дополнительных raw-полей",
        "state_dtype":"FP16 или BF16 исходного состояния", "state_encoding":"кодировка uint16 битов", "input_text":"приватное условие задачи",
        "rendered_prompt":"приватный текст шаблона чата", "decoded_output":"приватный декодированный ответ", "generated_tokens":"число G позиций",
        "prompt_tokens":"число P позиций", "sample_seed":"seed генерации", "stop_reason":"почему завершилась генерация", "peak_vector_frames":"пиковое число кадров в буфере",
    }
    rows += [
        {"field": "manifest."+name, "category": "manifest attribute", "dtype_shape": "JSON scalar/text", "coverage": "402/402", "cadence": "один на случай", "interpretation": meaning, "limitations": "Метаданные, не активация; приватные тексты остаются локально.", "ml_input": "Provenance/контроль совместимости; не включать текст/метку в X."}
        for name, meaning in manifest_attrs.items()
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
    for row in rows:
        row.update(describe(row))
        name = row["field"]
        if name in {"prompt_ids", "generated_ids", "top_ids"} or name.startswith("top_ids rank"):
            example = "Условно: token ID 42 (для текста нужен токенизатор)."
        elif "fp16" in name:
            example = "Условно: uint16 bits 0x3c00 → FP16 1.0."
        elif "positions" in name:
            example = "Условно: позиции [0, 2, 5] (индексы с нуля)."
        elif "mask" in name or "present" in name:
            example = "Условно: [0, 1, 1] (0/1)."
        elif "_n" in name or "generated_roles" in name:
            example = "Условно: n=2 или роль 1=R."
        elif "_m2" in name:
            example = "Условно: для [2,4] M2=2; variance=2/(2−1)."
        elif "_mean" in name:
            example = "Условно: для [2,4] mean=3."
        elif name.startswith("geometry channel: h2"):
            example = "Условно: h=(3,4) → h²=25."
        elif "geometry" in name:
            example = "Условно: r·a=3.5, h²=25 (единицы состояния²)."
        elif "logit" in name or "logZ" in name:
            example = "Условно: logits [3,1] → top-1=3."
        elif "entropy" in name:
            example = "Условно: два равных кандидата → ln(2) nats."
        elif "logp" in name:
            example = "Условно: exp(logp)=0.25 → logp≈−1.386."
        else:
            example = "См. учебный пример в локальном ноутбуке; схема без приватных значений."
        row["synthetic_example"] = example
        if name.startswith(("phase_", "phase:")) or name in {"q_mask", "generated_roles", "service_mask"}:
            section = "eos-phases"
        elif name.startswith(("raw_", "sparse_", "anchor")) or name.startswith("state location:"):
            section = "eos-vectors"
        elif "geometry" in name or name.startswith("geometry channel:"):
            section = "eos-geometry"
        elif name.startswith(("top_", "output_metrics")) or name == "generated_ids":
            section = "eos-token"
        else:
            section = "eos-fields"
        row["guide"] = "../../data/eos-explorer/eos_explorer_ru.html#" + section + " | model_map.svg"
    return rows


def write_catalog(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = catalog_rows()
    columns = ["field", "plain_kind", "where_measured", "number_means", "plain_example",
               "compare_or_predict", "limitations", "dtype_shape", "coverage", "guide"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def write_catalog_html(path: Path) -> None:
    """A portable search page; data definitions are embedded, never private values."""
    import html
    records = catalog_rows()
    groups = [
        ("Поток токенов", "prompt_ids", "generated_ids", "q_mask", "generated_roles", "service_mask"),
        ("Выбор токена", "top_ids", "top_logits", "output_metrics"),
        ("Геометрия каждого токена", "prompt_geometry", "generated_geometry"),
        ("Сводки Q/R/A/G", "phase_geometry_n", "phase_geometry_mean", "phase_geometry_m2", "phase_h_n", "phase_h_mean", "phase_h_m2"),
        ("Выбранные векторы", "anchor_positions", "anchor_present", "anchors_h_fp16", "sparse_positions", "sparse_selection_roles", "sparse_h_fp16"),
        ("Дополнительно в raw subset", "raw_q_positions", "raw_g_positions", "raw_q_h_fp16", "raw_q_a_fp16", "raw_q_m_fp16", "raw_g_h_fp16", "raw_g_a_fp16", "raw_g_m_fp16"),
    ]
    def esc(value): return html.escape(str(value), quote=True)
    overview = "".join(f'<tr><th>{esc(label)}</th><td>{len(names)}</td><td>{", ".join(f"<a href=\"#{esc(name)}\">{esc(name)}</a>" for name in names)}</td></tr>' for label,*names in groups)
    rows_html = "".join(
        f'<tr id="{esc(r["field"])}"><td><code>{esc(r["field"])}</code></td>'
        f'<td>{esc(r["plain_kind"])}</td><td>{esc(r["number_means"])}</td>'
        f'<td><details><summary>Где, пример и применение</summary>'
        f'<p><b>Где:</b> {esc(r["where_measured"])}</p>'
        f'<p><b>Пример:</b> {esc(r["plain_example"])}</p>'
        f'<p><b>Что сравнить:</b> {esc(r["compare_or_predict"])}</p>'
        f'<p><b>Ограничение:</b> {esc(r["limitations"])}</p>'
        f'<p><b>Техническая форма:</b> {esc(r["dtype_shape"])}; {esc(r["coverage"])}</p>'
        f'<a href="model_map.svg">карта</a> · <a href="{esc(r["guide"].split(" | ")[0])}">урок</a>'
        f'</details></td></tr>' for r in records)
    page = f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EOS — понятный каталог измерений</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1500px;margin:auto;padding:1rem;color:#182633}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #bdcbd4;padding:.55rem;vertical-align:top}}th{{background:#e8f3f6;text-align:left;position:sticky;top:0}}tr:nth-child(even){{background:#f7fafb}}
input{{font:inherit;width:min(100%,40rem);padding:.6rem;border:2px solid #176a83;border-radius:.3rem}}.scroll{{overflow-x:auto}}a{{color:#075b76}}code{{white-space:nowrap}}.small{{font-size:.94rem}}details p{{margin:.45rem 0}}summary{{cursor:pointer;color:#075b76;font-weight:600}}#catalog td:first-child{{width:18%}}#catalog td:nth-child(2){{width:15%}}</style>
<h1>EOS: что означает каждое сохранённое число</h1><p>Это техническая опись, включая служебные поля. Для выбора входов предиктора начните с <a href="feature_atlas.html">атласа признаков</a>. Здесь можно найти каждое имя поля или обычное слово, например «неопределённость» или «конец ответа». В строках есть только придуманные примеры без приватных данных.</p>
<p><a href="feature_atlas.html">Атлас признаков</a> · <a href="model_map.svg">Карта прохода модели</a> · <a href="feature_catalog.csv">CSV для фильтра Excel</a> · <a href="README.md">Как запустить учебный ноутбук</a></p>
<h2>Шесть семейств данных: 22 общих + 8 дополнительных HDF5 полей</h2><div class="scroll"><table><thead><tr><th>Семейство</th><th>Полей</th><th>Имена</th></tr></thead><tbody>{overview}</tbody></table></div>
<label for="search"><b>Поиск:</b></label> <input id="search" type="search" placeholder="Например: h2, raw_g, logZ, service, M2, role 2"> <span id="count" aria-live="polite"></span>
<details><summary>Короткий словарь для первого чтения</summary><p>Токен — часть текста или служебный знак; его ID — номер в словаре модели. Промпт — вход с шаблоном чата; генерация — созданные токены. Блок — один из 36 этапов обработки. Скрытый вектор — 4096 чисел в одной позиции блока. Логит — балл кандидата, ещё не вероятность. Ранг — место кандидата среди 20 лидеров, начиная с 1. Фаза — группа токенов: вопрос Q, рассуждение R, ответ A либо неразмеченная генерация G. Среднее — сумма значений, делённая на число токенов n. M2 — сумма квадратов отклонений; выборочная дисперсия равна M2/(n−1) только при n&gt;1. FP16 — способ хранения дробного числа; битовые uint16 нужно декодировать, а не использовать как обычные целые.</p>
<p>В формах P — число токенов промпта, G — генерации, S — число выбранных точек. Индексы массивов начинаются с нуля, а ранги кандидатов здесь — с 1. Пустая фаза с n=0 не содержит наблюдений.</p></details>
<div class="scroll"><table id="catalog" class="small"><thead><tr><th>Поле / часть поля</th><th>Что это</th><th>Что означает число</th><th>Подробнее</th></tr></thead><tbody>{rows_html}</tbody></table></div>
<script>const input=document.getElementById('search'),rows=[...document.querySelectorAll('#catalog tbody tr')],count=document.getElementById('count');
function filter(){{const terms=input.value.toLocaleLowerCase('ru').trim().split(/\\s+/).filter(Boolean);let n=0;for(const row of rows){{let show=terms.every(t=>row.textContent.toLocaleLowerCase('ru').includes(t));row.hidden=!show;if(show)n++;}}count.textContent=n+' из '+rows.length+' строк';}}
input.addEventListener('input',filter);filter();</script></html>'''
    path.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "data" / "eos-explorer"
    out.mkdir(parents=True, exist_ok=True)
    nb_path = out / "eos_explorer_ru.ipynb"
    nb_path.write_text(json.dumps(tutorial_notebook(root), ensure_ascii=False, indent=1), encoding="utf-8")
    write_catalog(root / "docs" / "eos-explorer" / "feature_catalog.csv")
    write_catalog_html(root / "docs" / "eos-explorer" / "feature_catalog.html")
    print(nb_path)
    print(root / "docs" / "eos-explorer" / "feature_catalog.csv")


if __name__ == "__main__":
    main()
