"""Small CPU-only presentation helpers for the private beginner notebook."""
from __future__ import annotations

import csv
import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from html import escape

CHANNELS = ("r2", "a2", "m2", "ra", "rm", "am", "a_plus_m2", "h2", "u2", "ru", "uh", "rh", "h_minus_r2")
CHANNEL_LABELS = (
    "Длина входа блока²", "Длина добавки attention²", "Длина добавки MLP²",
    "Согласование входа и attention", "Согласование входа и MLP", "Согласование attention и MLP",
    "Длина суммы добавок²", "Длина выхода блока²", "Длина перед MLP²",
    "Согласование входа и состояния перед MLP", "Согласование перед MLP и выхода",
    "Согласование входа и выхода", "Изменение за блок²",
)


def _show_figure(fig, alt: str) -> None:
    image = BytesIO()
    fig.savefig(image, format="png", bbox_inches="tight", dpi=125)
    display(HTML('<img style="max-width:100%" alt="' + escape(alt, quote=True) +
                 '" src="data:image/png;base64,' + b64encode(image.getvalue()).decode("ascii") + '">'))
    plt.close(fig)


def _read_rows(root: Path) -> list[dict]:
    with (root / "data/eos-corpus/ready.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 402:
        raise ValueError(f"Ожидались 402 локальных случая; найдено {len(rows)}")
    return rows


def _path(root: Path, row: dict) -> Path:
    return root / "data/eos-corpus" / row["h5_path"]


def show_inventory(root: Path) -> None:
    """Five cards and one coverage figure, with only public schema counts."""
    rows = _read_rows(root)
    raw_count = 0
    for row in rows:
        with h5py.File(_path(root, row)) as file:
            raw_count += "raw_q_positions" in file
    cards = [
        ("402", "сохранённых случаев", "Это отобранные EOS-запуски, а не все задачи."),
        ("22", "общих поля в каждом", "Токены, показатели выбора, геометрия и сводки."),
        ("8", "дополнительных полей", f"Есть только в {raw_count} расширенных случаях."),
        ("13", "геометрических чисел", "Для каждого токена и каждого из 36 блоков."),
        ("20", "лидеров выбора", "Двадцать кандидатов, а не полный словарь."),
    ]
    display(HTML('<div style="display:flex;flex-wrap:wrap;gap:12px">' + ''.join(
        f'<div style="border:1px solid #abcbd1;border-top:5px solid #16748a;border-radius:8px;padding:12px;width:190px">'
        f'<strong style="font-size:28px">{n}</strong><br><b>{title}</b><br>{detail}</div>'
        for n, title, detail in cards) + '</div>'))
    names = ["Токены и маски", "Баллы выбора", "Геометрия", "Фазовые сводки", "Выбранные векторы", "Расширенные векторы"]
    counts = [5, 3, 2, 6, 6, 8]
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    bars = ax.barh(names[::-1], counts[::-1], color=["#db9d2a", "#258a70", "#437bb2", "#437bb2", "#437bb2", "#437bb2"])
    for bar in bars:
        ax.text(bar.get_width() + .13, bar.get_y() + bar.get_height()/2, str(int(bar.get_width())), va="center")
    ax.set(xlim=(0, 9), xlabel="Число полей", title="Где искать нужное измерение")
    ax.spines[["top", "right"]].set_visible(False)
    _show_figure(fig, "Шесть семейств данных: пять общих семейств дают 22 поля, расширенные векторы добавляют 8 полей в 18 случаях.")
    display(HTML('<p><b>Порядок чтения:</b> сначала токены и выбор следующего токена; затем измерения внутри блока; после этого сводки и выбранные векторы. '
                 '<a href="../../docs/eos-explorer/feature_catalog.html">Найти любое поле в каталоге →</a></p>'))


def choose_example(root: Path) -> dict:
    """Choose the median-length extended case without loading activation arrays."""
    raw = []
    for row in _read_rows(root):
        with h5py.File(_path(root, row)) as file:
            if "raw_q_positions" in file:
                raw.append(row)
    if len(raw) != 18:
        raise ValueError(f"Ожидались 18 расширенных случаев; найдено {len(raw)}")
    raw.sort(key=lambda r: (int(r["generated_tokens"]), r["case_id"]))
    return raw[len(raw)//2]


def choose_case(root: Path, index: int) -> dict:
    """Choose any case by its zero-based row number in ready.csv."""
    rows = _read_rows(root)
    if not 0 <= index < len(rows):
        raise ValueError(f"Номер случая должен быть от 0 до {len(rows)-1}")
    return rows[index]


def show_example(root: Path, row: dict) -> None:
    with h5py.File(_path(root, row)) as file:
        manifest = json.loads(file.attrs["manifest"])
        prompt = file["prompt_ids"].shape[0]
        generated = file["generated_ids"].shape[0]
        q = int(file["q_mask"][:].sum())
        sparse = len(file["sparse_positions"])
    def short(text: str, limit: int = 190) -> str:
        flat = " ".join(text.split())
        return escape(flat[:limit] + ("…" if len(flat) > limit else ""))
    display(HTML(f'<div style="border-left:5px solid #16748a;background:#f2f8fa;padding:14px">'
                 f'<b>Один реальный случай:</b> {escape(row["case_id"])}<br>'
                 f'<b>Условие:</b> {short(manifest["input_text"])}<br>'
                 f'<b>Начало вывода:</b> {short(manifest["decoded_output"])}<br>'
                 f'Вход: {prompt} токенов, из них {q} внутри условия. Создано {generated} токенов; '
                 f'для {sparse} выбранных мест сохранены отдельные векторы.</div>'))


def suggest_token(root: Path, row: dict) -> int:
    """Choose an early content step with a visible, nontrivial choice."""
    with h5py.File(_path(root, row)) as file:
        limit = min(150, len(file["generated_ids"]))
        metrics = file["output_metrics"][:limit, :]
        roles = file["generated_roles"][:limit]
    probability = np.exp(metrics[:, 2])
    candidates = np.flatnonzero((roles <= 2) & (metrics[:, 1] > .5) &
                                (probability > .2) & (probability < .8))
    return int(candidates[np.argmin(np.abs(metrics[candidates, 1] - 1.5))]) if len(candidates) else 0


def show_one_choice(root: Path, row: dict, position: int = 0) -> None:
    with h5py.File(_path(root, row)) as file:
        total = file["generated_ids"].shape[0]
        if not 0 <= position < total:
            raise ValueError(f"Позиция должна быть в пределах 0..{total-1}")
        chosen = int(file["generated_ids"][position])
        leader = int(file["top_ids"][position, 0])
        leader_score = float(file["top_logits"][position, 0])
        second_score = float(file["top_logits"][position, 1])
        logz, entropy, logp, policy = map(float, file["output_metrics"][position])
        role = int(file["generated_roles"][position])
    role_name = {1: "до границы рассуждения", 2: "после границы, в ответе", 3: "служебный", 4: "граница неизвестна"}.get(role, "неизвестно")
    display(HTML(f'<div style="border:1px solid #abcbd1;padding:14px;border-radius:8px">'
                 f'<b>Шаг {position}: модель собирается выбрать следующий токен.</b><ol>'
                 f'<li>Лучший кандидат — ID {leader}, его балл {leader_score:.2f}; отрыв от второго {leader_score-second_score:.2f}.</li>'
                 f'<li>Фактически выбран ID {chosen}. Его базовая вероятность ≈ {np.exp(logp):.4f}.</li>'
                 f'<li>Неопределённость полного словаря: {entropy:.2f} нат. Токен находится {role_name} (код {role}).</li></ol>'
                 f'<small>Четыре исходных числа: logZ={logz:.2f}, entropy={entropy:.2f}, '
                 f'logp={logp:.2f}, policy_logp={policy:.2f}. При greedy policy_logp=0 '
                 f'описывает правило выбора, а не вероятность токена по исходной модели.</small></div>'))


def show_state_curve(root: Path, row: dict, block: int = 5, channel: int = 12) -> None:
    if not (0 <= block < 36 and 0 <= channel < 13):
        raise ValueError("Блок 0..35, канал 0..12")
    with h5py.File(_path(root, row)) as file:
        count = file["generated_ids"].shape[0]
        stride = max(1, int(np.ceil(count / 450)))
        positions = np.arange(0, count, stride)
        values = file["generated_geometry"][positions, block, channel]
        selected = file["sparse_positions"][:]
        marked = selected[::max(1, len(selected)//14)]
        marked_values = file["generated_geometry"][marked, block, channel]
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    ax.plot(positions, values, color="#16748a", linewidth=1.2, label="геометрия ответа (на графике часть точек)")
    ax.scatter(marked, marked_values, color="#ce7a16", marker="|", s=90, label="часть точек с отдельным h-вектором")
    ax.set(xlabel="номер уже поданного токена ответа", ylabel=CHANNEL_LABELS[channel],
           title=f"Как меняется состояние после токена: блок {block}, канал {CHANNELS[channel]}")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _show_figure(fig, f"Кривая показателя {CHANNELS[channel]} после токенов ответа на блоке {block}; оранжевые штрихи отмечают часть позиций с отдельными векторами.")
    display(HTML('<p>Каждая точка линии измерена <b>после</b> подачи токена этого номера. '
                 'Для того же номера баллы выбора из предыдущего шага относятся к моменту <b>до</b> подачи. '
                 'Канал — одно число из внутреннего вектора, а не полная запись вектора.</p>'))


def show_phases(root: Path, row: dict, block: int = 5, channel: int = 12) -> None:
    names = ("Условие Q", "Рассуждение R", "Ответ A", "Без разделения G")
    with h5py.File(_path(root, row)) as file:
        meta = json.loads(file.attrs["manifest"])
        counts = file["phase_geometry_n"][:]
        means = file["phase_geometry_mean"][:, block*13 + channel]
        m2 = file["phase_geometry_m2"][:, block*13 + channel]
    lines = []
    for name, n, mean, spread in zip(names, counts, means, m2):
        summary = "пусто" if n == 0 else f"среднее {mean:.2f}; M2 {spread:.2f}"
        lines.append(f'<tr><td style="padding:10px;border:1px solid #abcbd1">{name}</td>'
                     f'<td style="padding:10px;border:1px solid #abcbd1">{n}</td>'
                     f'<td style="padding:10px;border:1px solid #abcbd1">{summary}</td></tr>')
    display(HTML('<table style="border-collapse:collapse;width:100%;font-size:16px;text-align:left">'
                 '<tr><th>Какие токены</th><th>Сколько вошло</th><th>Итог для выбранного канала и блока</th></tr>'
                 + ''.join(lines) + '</table>'
                 f'<p>Статус границы: {escape(meta["phase_status"])}. При n=0 фазу нельзя сравнивать. '
                 'Среднее — типичный уровень; M2 — сумма квадратов отклонений, ещё не дисперсия. '
                 'Порядок токенов внутри фазы в этой таблице утрачен.</p>'))


def show_vector_availability(root: Path, row: dict) -> None:
    with h5py.File(_path(root, row)) as file:
        sparse = len(file["sparse_positions"])
        raw_q = len(file["raw_q_positions"]) if "raw_q_positions" in file else 0
        raw_g = len(file["raw_g_positions"]) if "raw_g_positions" in file else 0
        total = len(file["generated_ids"])
        bit = file["sparse_h_fp16"][0, 0, 0]
        decoded = np.asarray([bit], dtype="<u2").view("<f2")[0]
    display(HTML(f'<p>В этом случае есть <b>{sparse}</b> выбранных позиций с h-векторами '
                 f'из <b>{total}</b> токенов ответа. В расширенной части: <b>{raw_q}</b> '
                 f'позиций вопроса и <b>{raw_g}</b> позиций ответа с h/a/m-векторами. '
                 f'Один сохранённый uint16 — {int(bit)} — после чтения как FP16 даёт {float(decoded):.4g}. '
                 'Так читают координату, но по ней одной нельзя судить обо всём векторе.</p>'))
