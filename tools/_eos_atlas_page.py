"""Render the public EOS atlas and its auditable grouping map."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

from _eos_atlas_rows import ROWS


CATEGORIES = {
    "sequence": "Текст и токены",
    "output": "Баллы и выбор",
    "geometry": "Геометрия блока",
    "phase": "Сводки фаз",
    "vector": "Сохранённые векторы",
}

EXCLUSIONS = {
    "anchor_positions": ("needed-to-decode metadata/control", "Позиции трёх якорей; используют вместе с anchors_h_fp16."),
    "anchor_present": ("needed-to-decode metadata/control", "Показывает, какие якорные векторы настоящие, а где нулевой заполнитель."),
    "generated_roles": ("needed-to-decode metadata/control", "Разметка частей ответа после генерации; выбирает токены для фазовых сводок."),
    "q_mask": ("needed-to-decode metadata/control", "Отмечает токены исходного условия внутри оформленного промпта."),
    "service_mask": ("needed-to-decode metadata/control", "Метка служебных токенов, исключаемых из содержательных фазовых сводок."),
    "sparse_positions": ("needed-to-decode metadata/control", "Индексы выбранных токенов для sparse_h_fp16."),
    "sparse_selection_roles": ("needed-to-decode metadata/control", "Причины отбора кадров; это схема выборки, а не измерение модели."),
    "raw_q_positions": ("needed-to-decode metadata/control", "Индексы токенов условия для редких raw-векторов."),
    "raw_g_positions": ("needed-to-decode metadata/control", "Индексы токенов ответа для редких raw-векторов."),
    "manifest.case_id": ("needed-to-decode metadata/control", "Идентичность случая."),
    "manifest.family_id": ("needed-to-decode metadata/control", "Семья вариантов; все варианты одной семьи остаются в одном split."),
    "manifest.variant_id": ("needed-to-decode metadata/control", "Идентичность варианта условия."),
    "manifest.format": ("needed-to-decode metadata/control", "Версия формата архива."),
    "manifest.input_sha256": ("needed-to-decode metadata/control", "Контрольная сумма исходного условия."),
    "manifest.model": ("needed-to-decode metadata/control", "Имя и ревизия checkpoint для интерпретации измерений."),
    "manifest.max_new_tokens": ("needed-to-decode metadata/control", "Лимит генерации, а не наблюдаемая активация."),
    "manifest.max_prompt_tokens": ("needed-to-decode metadata/control", "Лимит длины входа."),
    "manifest.do_sample": ("needed-to-decode metadata/control", "Правило выбора токенов при сборе."),
    "manifest.temperature": ("needed-to-decode metadata/control", "Температура правила выбора; нужна для толкования policy_logp."),
    "manifest.layers": ("needed-to-decode metadata/control", "Номера блоков для sparse-векторов."),
    "manifest.geometry_channels": ("needed-to-decode metadata/control", "Число геометрических каналов, проверка схемы."),
    "manifest.phase_status": ("needed-to-decode metadata/control", "Качество границы между частями ответа."),
    "manifest.selection_seed": ("needed-to-decode metadata/control", "Зерно отбора редких кадров."),
    "manifest.selection_algorithm": ("needed-to-decode metadata/control", "Алгоритм отбора редких кадров."),
    "manifest.collector_sha256": ("needed-to-decode metadata/control", "Хэш кода сборщика для воспроизводимости."),
    "manifest.store_sha256": ("needed-to-decode metadata/control", "Хэш кода записи для воспроизводимости."),
    "manifest.raw_subset": ("needed-to-decode metadata/control", "Флаг наличия шести дополнительных raw-векторов и двух массивов позиций."),
    "manifest.state_dtype": ("needed-to-decode metadata/control", "Исходный тип чисел внутренних состояний."),
    "manifest.state_encoding": ("needed-to-decode metadata/control", "Как интерпретировать сохранённые биты векторов."),
    "manifest.prompt_tokens": ("needed-to-decode metadata/control", "Дублирует длину prompt_ids, полезно для проверки."),
    "manifest.generated_tokens": ("needed-to-decode metadata/control", "Дублирует длину generated_ids, полезно для проверки."),
    "manifest.stop_reason": ("needed-to-decode metadata/control", "Причина окончания сбора; контекст наблюдения."),
    "manifest.sample_seed": ("needed-to-decode metadata/control", "Зерно случайного выбора токенов."),
    "manifest.peak_vector_frames": ("needed-to-decode metadata/control", "Диагностика памяти сборщика, не сигнал сети."),
    "attr.manifest": ("needed-to-decode metadata/control", "JSON-оболочка всех полей manifest.*."),
    "attr.manifest_sha256": ("needed-to-decode metadata/control", "Контрольная сумма манифеста."),
    "attr.payload": ("needed-to-decode metadata/control", "Схема и контрольные суммы H5-наборов."),
    "ready.csv.historical_robust": ("label/leakage", "Историческая целевая метка семейства; запрещена как входной признак."),
}

CONTAINERS = {
    "output_metrics": {"classification": "direct activation/output feature candidate", "reason": "Четыре разных выходных показателя разнесены по каналам; контейнер не дублирует отдельную строку.", "channels": [f"output_metrics[{index}]" for index in range(4)]},
    "prompt_geometry": {"classification": "direct activation/output feature candidate", "reason": "Тринадцать разных величин для токенов входа разнесены по каналам.", "channels": [f"prompt_geometry[{index}]" for index in range(13)]},
    "generated_geometry": {"classification": "direct activation/output feature candidate", "reason": "Тринадцать тех же величин для токенов ответа разнесены по каналам.", "channels": [f"generated_geometry[{index}]" for index in range(13)]},
}


def grouping_manifest() -> dict:
    assignments: dict[str, dict] = {}
    for row in ROWS:
        for source in row["sources"]:
            if source in assignments or source in EXCLUSIONS:
                raise ValueError(f"duplicate source: {source}")
            assignments[source] = {"classification": row["classification"], "row": row["id"]}
    for source, (classification, reason) in EXCLUSIONS.items():
        if source in assignments:
            raise ValueError(f"duplicate exclusion: {source}")
        assignments[source] = {"classification": classification, "excluded_reason": reason}
    for name, container in CONTAINERS.items():
        if any(source not in assignments for source in container["channels"]):
            raise ValueError(f"incomplete split container: {name}")
    dataset_names = {source.split("[")[0] for source in assignments if not source.startswith(("manifest.", "attr.", "ready.csv."))} | set(CONTAINERS)
    return {
        "source_of_truth": ["data/eos-corpus/_staging_results_zip/aimo-src/research/_collector.py", "data/eos-corpus/_staging_results_zip/aimo-src/research/_activation_store.py"],
        "principle": "Один канал или самостоятельное поле имеет ровно одну строку либо явное исключение. Контейнеры output_metrics и geometry делятся на каналы и сами не дублируют признак.",
        "rows": [{"id": row["id"], "name": row["name"], "classification": row["classification"], "sources": row["sources"]} for row in ROWS],
        "containers": CONTAINERS,
        "expected_dataset_counts": {name: (18 if name.startswith("raw_") else 402) for name in sorted(dataset_names)},
        "expected_manifest_fields": sorted(source.removeprefix("manifest.") for source in assignments if source.startswith("manifest.")),
        "expected_h5_attrs": ["manifest", "manifest_sha256", "payload"],
        "assignments": dict(sorted(assignments.items())),
    }


def make_html() -> str:
    headings = ["Поле", "Что за данные", "Форма простыми словами", "Где в модели", "Что это", "Где и что: подробно", "Охват", "Ограничение"]
    main_rows = []
    auxiliary_rows = []
    for row in ROWS:
        cells = [f'<span class="badge {row["family"]}">{CATEGORIES[row["family"]]}</span><div class="row-name">{escape(row["name"])}</div><code>{escape("; ".join(row["sources"]))}</code>']
        cells += [escape(row[key]) for key in ("kind", "shape", "where", "what", "detail", "coverage", "limitation")]
        if len(cells) != 8 or any(not cell.strip() for cell in cells):
            raise ValueError(f"missing atlas cell: {row['id']}")
        target = auxiliary_rows if row["classification"] == "auxiliary sequence feature candidate" else main_rows
        target.append(f'<tr id="{row["id"]}" data-family="{row["family"]}">' + "".join(f'<td data-label="{headings[i]}">{cell}</td>' for i, cell in enumerate(cells)) + '</tr>')
    chips = "".join(f'<button type="button" data-filter="{key}" aria-pressed="false">{value}</button>' for key, value in CATEGORIES.items() if key != "sequence")
    heading_html = "".join(f"<th scope=\"col\">{heading}</th>" for heading in headings)
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>Полный атлас признаков EOS</title>
<style>
:root{{--ink:#173047;--muted:#526b7a;--line:#c8d8df;--paper:#f5f8f9}}*{{box-sizing:border-box}}body{{margin:0;background:#eef4f5;color:var(--ink);font:15px/1.48 system-ui,"Segoe UI",sans-serif}}a{{color:#075e79}}header{{padding:1.45rem max(1.5rem,calc((100vw - 2200px)/2));background:#16364a;color:#fff}}header h1{{font-size:clamp(1.8rem,2.7vw,2.7rem);margin:0 0 .4rem}}header p{{max-width:88ch;margin:.3rem 0;color:#d9e8ee}}header a{{color:#b5e8ff}}.layout{{display:grid;grid-template-columns:minmax(0,1fr) minmax(355px,27%);gap:1rem;max-width:2400px;margin:auto;padding:1rem}}.table-panel,.map-panel,.appendix{{background:#fff;border:1px solid var(--line);border-radius:14px;box-shadow:0 4px 20px #143c4f0c}}.table-panel{{min-width:0;overflow:hidden}}.panel-head{{padding:1rem 1.2rem;border-bottom:1px solid var(--line)}}.panel-head h2,.map-panel h2{{font-size:1.2rem;margin:0 0 .25rem}}.panel-head p,.map-panel p{{margin:.25rem 0;color:var(--muted)}}.controls{{padding:.8rem 1.2rem;border-bottom:1px solid var(--line)}}#search{{width:min(100%,580px);font:inherit;padding:.55rem .7rem;border:1px solid #8da8b6;border-radius:8px}}.chips{{display:flex;flex-wrap:wrap;gap:.35rem;margin:.6rem 0}}button{{font:inherit;color:var(--ink);background:#fff;border:1px solid #9eb8c5;border-radius:18px;padding:.25rem .65rem;cursor:pointer}}button[aria-pressed=true]{{background:#16364a;color:#fff}}#count{{color:var(--muted);margin:.25rem 0}}.table-scroll{{overflow-x:auto}}#atlas{{min-width:1650px;width:100%;border-collapse:collapse;table-layout:fixed}}#atlas th:nth-child(1){{width:12%}}#atlas th:nth-child(2){{width:9%}}#atlas th:nth-child(3){{width:11%}}#atlas th:nth-child(4){{width:16%}}#atlas th:nth-child(5){{width:15%}}#atlas th:nth-child(6){{width:19%}}#atlas th:nth-child(7){{width:9%}}#atlas th:nth-child(8){{width:9%}}thead th{{background:#e6eff2;text-align:left;padding:.8rem .68rem;vertical-align:top;font-size:.91rem;line-height:1.3}}tbody td{{border-top:1px solid #d9e5e9;padding:.85rem .68rem;vertical-align:top;overflow-wrap:anywhere}}tbody tr:nth-child(even){{background:#f8fbfc}}tbody tr:target{{background:#fff6df}}tr[hidden]{{display:none}}td code{{font:13px/1.45 ui-monospace,Consolas,monospace;color:#0a5875}}.row-name{{font-weight:750;margin:.4rem 0}}td:nth-child(2){{font-weight:600}}.badge{{display:inline-block;border-radius:5px;padding:.12rem .35rem;font-size:.78rem;font-weight:700}}.sequence{{background:#e8ddf5;color:#583b80}}.output{{background:#ffead7;color:#814b1d}}.geometry{{background:#dcf1e4;color:#23633e}}.phase{{background:#e2eafa;color:#365590}}.vector{{background:#fff0d4;color:#835313}}.map-panel{{padding:1rem;align-self:start;position:static}}.map-panel img{{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:8px}}.map-panel .map-open{{display:block;margin-top:.6rem}}.appendix{{grid-column:1/-1;padding:1rem 1.2rem}}.appendix h2{{margin:.1rem 0 .5rem}}.appendix p{{max-width:120ch}}.quiet{{color:var(--muted)}}@media(max-width:1300px){{.layout{{grid-template-columns:1fr}}.map-panel{{position:static;max-width:850px}}}}@media(max-width:700px){{.layout{{padding:.5rem;gap:.5rem}}header{{padding:1rem}}.map-panel{{order:1}}.table-panel{{order:2}}.appendix{{order:3}}.panel-head,.controls{{padding:.8rem}}.table-scroll{{overflow:visible}}#atlas,#atlas tbody{{display:block;width:100%;min-width:0}}#atlas thead{{display:none}}#atlas tr{{display:block;border-bottom:8px solid #e8f0f2}}#atlas td{{display:block;width:100%;border:0;padding:.48rem .8rem}}#atlas td:before{{content:attr(data-label);display:block;color:var(--muted);font-size:.76rem;font-weight:700;text-transform:uppercase;letter-spacing:.04em;margin-bottom:.12rem}}}}
</style><style>.auxiliary-panel{{grid-column:1/-1}}#auxiliary{{width:100%;min-width:1650px;border-collapse:collapse;table-layout:fixed}}#auxiliary th:nth-child(1){{width:12%}}#auxiliary th:nth-child(2){{width:9%}}#auxiliary th:nth-child(3){{width:11%}}#auxiliary th:nth-child(4){{width:16%}}#auxiliary th:nth-child(5){{width:15%}}#auxiliary th:nth-child(6){{width:19%}}#auxiliary th:nth-child(7){{width:9%}}#auxiliary th:nth-child(8){{width:9%}}@media(max-width:700px){{#auxiliary,#auxiliary tbody{{display:block;width:100%;min-width:0}}#auxiliary thead{{display:none}}#auxiliary tr{{display:block;border-bottom:8px solid #e8f0f2}}#auxiliary td{{display:block;width:100%;border:0;padding:.48rem .8rem}}#auxiliary td:before{{content:attr(data-label);display:block;color:var(--muted);font-size:.76rem;font-weight:700;text-transform:uppercase;letter-spacing:.04em;margin-bottom:.12rem}}}}#atlas tr[hidden],#auxiliary tr[hidden]{{display:none}}</style></head><body><header><h1>Полный атлас признаков EOS</h1><p>Какие данные сохранились после одного прохода модели, где они возникли и как их читать без догадок. Каждая строка описывает одну величину или группу повторений по токенам и блокам.</p><p><a href="README.md">Руководство</a> · <a href="grouping_manifest.json">Проверяемая группировка всех полей</a> · <a href="feature_catalog.html">Техническая опись</a></p></header>
<main class="layout"><section class="table-panel" aria-labelledby="table-title"><div class="panel-head"><h2 id="table-title">Численные признаки модели · {len(main_rows)} строк</h2><p>Баллы выбора, геометрия каждого блока, фазовые сводки и сохранённые векторы. Охват показывает, в скольких файлах есть массив; ограничение объясняет, когда заполненные числа не являются полноценным измерением.</p></div><div class="controls"><label for="search">Поиск по полю и описанию</label><br><input id="search" type="search" placeholder="Например: логит, внимание, разброс"><div class="chips"><button type="button" data-filter="all" aria-pressed="true">Все</button>{chips}</div><p id="count" aria-live="polite"></p></div><div class="table-scroll"><table id="atlas"><thead><tr>{heading_html}</tr></thead><tbody>{''.join(main_rows)}</tbody></table></div></section>
<aside class="map-panel"><h2>Где измерение в модели</h2><p>Один токен проходит через таблицу представлений, 36 блоков декодера, финальную нормализацию и языковую голову. Схема показывает также внутренности внимания и MLP, которые архив не сохраняет.</p><a href="model_map.svg"><img src="model_map.svg" alt="Схема Qwen3: токены, 36 блоков, attention, MLP, остаточные сложения и языковая голова; сохранённые и несохранённые сигналы отмечены цветом."></a><a class="map-open" href="model_map.svg">Открыть подробную SVG-схему</a><p class="quiet">Векторы сырых активаций есть только для выбранных позиций; непрерывные траектории каждого токена представлены 13 скалярами на блок.</p></aside>
<section class="table-panel auxiliary-panel" aria-labelledby="aux-title"><div class="panel-head"><h2 id="aux-title">Дополнительные признаки последовательности · {len(auxiliary_rows)} строки</h2><p>Тексты и номера токенов могут служить входом другого предиктора. Их доступность зависит от момента предсказания; это не служебные поля и не внутренняя активация сети.</p></div><div class="table-scroll"><table id="auxiliary"><thead><tr>{heading_html}</tr></thead><tbody>{''.join(auxiliary_rows)}</tbody></table></div></section>
<section class="appendix"><h2>Поля, которые помогают читать архив</h2><p>Маски, индексы позиций, настройки генерации, кодировка и контрольные суммы нужны для правильного выравнивания и проверки. Они перечислены по одному с причиной исключения в <a href="grouping_manifest.json">манифесте группировки</a>. Историческая семейная метка <code>historical_robust</code> — целевая переменная, а не вход предиктора; варианты одной семьи нужно держать в одном разбиении.</p><p>Сохранённые <code>uint16</code> векторные массивы — битовое представление FP16; перед вычислениями их нужно интерпретировать как FP16. Все 402 файла содержат EOS, поэтому выводы за пределы этой условной выборки не следуют. Для M2 выборочная дисперсия равна M2/(n−1) только при n&gt;1.</p><p class="quiet">Схема построена по хукам канонического сборщика и модели DeepSeek-R1-0528-Qwen3-8B. Не сохранены Q/K/V, веса внимания, выходы отдельных голов и полные потоки сырых векторов. <a href="feature_catalog_first10_prototype.html">Утверждённый прототип первых десяти полей</a> оставлен как исторический образец.</p></section></main>
<script>const rows=[...document.querySelectorAll('#atlas tbody tr')],aux=[...document.querySelectorAll('#auxiliary tbody tr')],search=document.querySelector('#search'),buttons=[...document.querySelectorAll('button[data-filter]')],count=document.querySelector('#count');let active='all';function update(){{const q=search.value.toLocaleLowerCase('ru');let n=0;for(const row of rows){{const ok=(active==='all'||row.dataset.family===active)&&row.textContent.toLocaleLowerCase('ru').includes(q);row.hidden=!ok;if(ok)n++}}for(const row of aux)row.hidden=!row.textContent.toLocaleLowerCase('ru').includes(q);count.textContent='Показано '+n+' из '+rows.length+' численных строк'}}search.addEventListener('input',update);for(const button of buttons)button.addEventListener('click',()=>{{active=button.dataset.filter;for(const item of buttons)item.setAttribute('aria-pressed',String(item===button));update()}});update();</script></body></html>'''
