"""Build the public, value-free EOS predictor atlas and model diagram."""
from __future__ import annotations

from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "eos-explorer"

# One row is one candidate input at one observation site and one transformation.
# Repeated layers, positions, phases, ranks and same-kind channels stay together.
# The storage names in ``fields`` also serve as the machine-checkable schema map.
ROWS = [
    dict(id="question-text", family="sequence", name="Исходный текст задачи", kind="текст до модели", shape="одна строка текста", where="До токенизатора: условие задачи, затем шаблон чата.", stored="manifest.input_text; manifest.rendered_prompt", coverage="402/402; весь текст входа", use="Текстовый предиктор может работать с формулировкой; шаблон показывает, что именно получила модель.", caveat="Частные условия: только локально. rendered_prompt включает оформление чата и не равен одному условию.", fields="manifest.input_text, manifest.rendered_prompt"),
    dict(id="prompt-ids", family="sequence", name="Токены входа", kind="наблюдённая последовательность", shape="P целых ID", where="После токенизатора, до embedding и первого блока.", stored="prompt_ids", coverage="402/402; каждый токен промпта", use="Состав, порядок и длина входа; можно построить локальное представление задачи.", caveat="ID — индекс в словаре, а не слово. Вход содержит и шаблон чата; q_mask помогает выбрать только условие.", fields="prompt_ids"),
    dict(id="generated-ids", family="sequence", name="Выбранные токены ответа", kind="наблюдённая последовательность", shape="G целых ID", where="После выбора очередного токена; этот ID затем подают на следующий проход.", stored="generated_ids", coverage="402/402; каждый шаг генерации", use="Длина и содержание продолжения; сопоставление с предшествующими баллами.", caveat="Токен p выбран по логитам до его повторной подачи; geometry[p] измерена уже после этой подачи.", fields="generated_ids"),
    dict(id="decoded-output", family="sequence", name="Декодированный ответ", kind="текст после модели", shape="одна строка текста", where="После генерации: токенизатор превращает выбранные ID в текст.", stored="manifest.decoded_output", coverage="402/402; весь созданный ответ", use="Текстовые признаки ответа и разбор его содержимого.", caveat="Частный ответ, остаётся локально. Это поздний признак: его нельзя подавать предиктору, который должен решить до генерации.", fields="manifest.decoded_output"),
    dict(id="top-ids", family="output", name="ID двадцати лучших кандидатов", kind="ранжированные ID", shape="G × 20 ID", where="Языковая голова: возможные следующие токены до выбора.", stored="top_ids[:, 0…19]", coverage="402/402; каждый шаг, ранги 1…20", use="Смена лидеров и сравнение выбранного токена со списком кандидатов.", caveat="Это только двадцать ID; за пределами списка кандидаты не сохранены. Сопоставляйте тот же ранг с top_logits.", fields="top_ids"),
    dict(id="top-logits", family="output", name="Баллы двадцати лучших кандидатов", kind="сырые баллы модели", shape="G × 20 чисел", where="После final RMSNorm и lm_head, до выбора токена.", stored="top_logits[:, 0…19]", coverage="402/402; каждый шаг, ранги 1…20", use="Разрыв между первым и вторым баллом, динамика по шагам.", caveat="Логиты не вероятности; из top-20 нельзя восстановить полное распределение словаря.", fields="top_logits"),
    dict(id="logz", family="output", name="Нормировщик баллов", kind="вычислено из всех логитов", shape="G чисел", where="На выходе lm_head, до выбора токена.", stored="output_metrics[:, 0] = logZ", coverage="402/402; каждый шаг", use="Вычислять log-вероятность сохранённых кандидатов: logit − logZ.", caveat="logZ получен по всему словарю при сборе; полный вектор логитов не сохранён.", fields="output_metrics[0]"),
    dict(id="entropy", family="output", name="Неопределённость распределения", kind="вычислено из всех логитов", shape="G чисел", where="После softmax по полному словарю, до выбора токена.", stored="output_metrics[:, 1] = entropy", coverage="402/402; каждый шаг", use="Сравнивать, насколько распределение следующего токена было рассеянным.", caveat="Единица — нат, не процент уверенности и не оценка правильности ответа.", fields="output_metrics[1]"),
    dict(id="base-logp", family="output", name="Базовая log-вероятность выбранного токена", kind="вычислено из всех логитов", shape="G чисел", where="После выбора известен ID; оценка относится к распределению lm_head до выбора.", stored="output_metrics[:, 2] = logp_chosen", coverage="402/402; каждый шаг", use="Оценивать неожиданность фактически выбранного токена по исходным логитам.", caveat="При sampling это может отличаться от вероятности по политике выбора.", fields="output_metrics[2]"),
    dict(id="policy-logp", family="output", name="Log-вероятность по правилу выбора", kind="вычислено из политики", shape="G чисел", where="На этапе greedy или sampling, после расчёта логитов.", stored="output_metrics[:, 3] = policy_logp", coverage="402/402; каждый шаг", use="Анализировать выбор с учётом температуры и способа генерации.", caveat="При greedy хранится 0 по контракту; это не значит, что базовая вероятность токена равна 1.", fields="output_metrics[3]"),
    dict(id="geom-square", family="geometry", name="Размеры состояний и вкладов", kind="квадраты длин векторов", shape="(P или G) × 36 × 7 каналов", where="В каждом decoder block: вход r, внимание a, состояние u, MLP m, выход h.", stored="prompt_geometry; generated_geometry — каналы r2, a2, m2, a_plus_m2, h2, u2, h_minus_r2", coverage="402/402; каждый токен × каждый блок", use="Сравнить величину входа, ветвей и изменения внутри блока по позициям.", caveat="Это скаляры, а не сохранённые векторы. Квадрат длины не равен длине; знак и направление утеряны. geometry генерации — после подачи токена.", fields="prompt_geometry[0,1,2,6,7,8,12], generated_geometry[0,1,2,6,7,8,12]"),
    dict(id="geom-dot", family="geometry", name="Взаимное направление состояний", kind="скалярные произведения", shape="(P или G) × 36 × 6 каналов", where="Между r, a, m, u, h в каждом decoder block.", stored="prompt_geometry; generated_geometry — каналы ra, rm, am, ru, uh, rh", coverage="402/402; каждый токен × каждый блок", use="Отследить согласование ветвей и поворот состояния в блоке.", caveat="Скалярное произведение зависит и от длины, и от угла; это не косинус без нормировки. u и h взяты из настоящих хуков, не восстановлены алгебраически.", fields="prompt_geometry[3,4,5,9,10,11], generated_geometry[3,4,5,9,10,11]"),
    dict(id="phase-n", family="phase", name="Сколько токенов вошло в фазовые сводки", kind="количество", shape="4 фазы", where="После выбора содержательных токенов фаз Q, R, A, G_unsegmented.", stored="phase_geometry_n; phase_h_n", coverage="402/402; одна сводка на фазу", use="Проверить, есть ли фаза, и учитывать длину при сравнении средних и разбросов геометрии и h.", caveat="Оба массива считают те же токены. R/A имеют смысл только при подтверждённой границе; иначе G_unsegmented. При n=0 среднее не наблюдалось.", fields="phase_geometry_n, phase_h_n"),
    dict(id="phase-geometry-mean", family="phase", name="Средняя геометрия фазы", kind="среднее скаляров", shape="4 фазы × 36 × 13", where="Среднее геометрии по содержательным токенам каждой фазы.", stored="phase_geometry_mean", coverage="402/402; одна сводка на фазу", use="Типичный уровень каждого из 13 каналов в каждом блоке.", caveat="Временной порядок внутри фазы потерян; при n=0 нулевая заготовка не является измерением.", fields="phase_geometry_mean"),
    dict(id="phase-geometry-m2", family="phase", name="Разброс геометрии фазы", kind="сумма квадратов отклонений", shape="4 фазы × 36 × 13", where="Разброс геометрии по содержательным токенам фазы.", stored="phase_geometry_m2", coverage="402/402; одна сводка на фазу", use="При n>1 получить выборочную дисперсию каждого канала: M2/(n−1).", caveat="M2 — ещё не дисперсия; при n≤1 выборочная дисперсия не определена.", fields="phase_geometry_m2"),
    dict(id="phase-h-mean", family="phase", name="Средний выходной вектор блока", kind="среднее по координатам", shape="4 фазы × 36 × 4096", where="h после полного decoder block, усреднён по содержательным токенам фазы.", stored="phase_h_mean", coverage="402/402; одна сводка на фазу", use="Сравнивать среднее направление состояния между фазами и случаями.", caveat="Не содержит отдельные токенные векторы. При n=0 нули — техническая заготовка.", fields="phase_h_mean"),
    dict(id="phase-h-m2", family="phase", name="Разброс выходного вектора блока", kind="сумма квадратов отклонений по координатам", shape="4 фазы × 36 × 4096", where="Для каждой координаты h после полного блока внутри одной фазы.", stored="phase_h_m2", coverage="402/402; одна сводка на фазу", use="При n>1 получить покоординатную выборочную дисперсию: M2/(n−1).", caveat="Это не ковариационная матрица и не дисперсия без деления. Порядок токенов не сохранён.", fields="phase_h_m2"),
    dict(id="anchor-h", family="vector", name="Выходы блоков в трёх опорных точках", kind="сырой вектор h", shape="3 × 36 × 4096", where="h после полного блока: конец условия, конец промпта, последний содержательный токен ответа.", stored="anchors_h_fp16", coverage="402/402; 3 точки × все блоки", use="Сравнивать конкретные внутренние состояния на одинаковых ориентирах.", caveat="uint16 — биты FP16, требуются reinterpretation. Третий ориентир может отсутствовать: проверять anchor_present; нулевой заполнитель не измерение.", fields="anchors_h_fp16"),
    dict(id="sparse-h", family="vector", name="Выходы выбранных блоков на редких токенах ответа", kind="сырой вектор h", shape="S≤32 × 12 × 4096", where="h после блока на выбранных содержательных токенах генерации.", stored="sparse_h_fp16", coverage="402/402; до 32 токенов, блоки 2,5,…,35", use="Сопоставлять детальный вектор с непрерывной геометрической траекторией.", caveat="Позиции задаёт sparse_positions; нужны для выравнивания. Это выбранная выборка, а не весь ответ; uint16 — биты FP16.", fields="sparse_h_fp16"),
    dict(id="raw-h", family="vector", name="Дополнительные выходы всех блоков", kind="сырой вектор h", shape="Qraw≤32 или Graw≤96 × 36 × 4096", where="h после полного блока на выбранных токенах условия и ответа.", stored="raw_q_h_fp16; raw_g_h_fp16", coverage="18/402; выбранные позиции × все блоки", use="Подробное сравнение пути выходного состояния по глубине на ограниченной подвыборке.", caveat="Для остальных 384 файлов этих массивов нет; позиции берутся из raw_q_positions/raw_g_positions. Нельзя переносить полноту raw на весь корпус.", fields="raw_q_h_fp16, raw_g_h_fp16"),
    dict(id="raw-a", family="vector", name="Дополнительные вклады внимания", kind="сырой вектор a", shape="Qraw≤32 или Graw≤96 × 36 × 4096", where="Выход self_attn.o_proj, до прибавления к residual r.", stored="raw_q_a_fp16; raw_g_a_fp16", coverage="18/402; выбранные позиции × все блоки", use="Анализировать векторный вклад всей ветви attention.", caveat="Это итоговый вклад после объединения голов и o_proj; Q/K/V, веса внимания и отдельные головы в архиве отсутствуют. uint16 — биты FP16.", fields="raw_q_a_fp16, raw_g_a_fp16"),
    dict(id="raw-m", family="vector", name="Дополнительные вклады MLP", kind="сырой вектор m", shape="Qraw≤32 или Graw≤96 × 36 × 4096", where="Выход mlp.down_proj, до второго residual сложения.", stored="raw_q_m_fp16; raw_g_m_fp16", coverage="18/402; выбранные позиции × все блоки", use="Анализировать векторный вклад MLP отдельно от attention.", caveat="Сохранён только итог gated MLP после down_proj, не gate/up промежуточные каналы. uint16 — биты FP16.", fields="raw_q_m_fp16, raw_g_m_fp16"),
]

EXCLUDED = [
    ("q_mask, service_mask, generated_roles", "Маски и коды разметки токенов; нужны для выбора Q/R/A и исключения служебных маркеров, но сами не являются измерением модели."),
    ("anchor_positions, anchor_present", "Координаты и проверка наличия трёх опорных векторов; без них нельзя читать anchors_h_fp16."),
    ("sparse_positions, sparse_selection_roles", "Координаты и причина отбора редких кадров; не считать схему отбора сигналом модели."),
    ("raw_q_positions, raw_g_positions", "Индексы токенов для редких raw-векторов в 18 файлах."),
    ("manifest: format, case_id, family_id, variant_id, input_sha256, model, max_new_tokens, max_prompt_tokens, do_sample, temperature, layers, geometry_channels, phase_status, selection_seed, selection_algorithm, collector_sha256, store_sha256, raw_subset, state_dtype, state_encoding, prompt_tokens, generated_tokens, stop_reason, sample_seed, peak_vector_frames", "Идентичность, настройки, схема хранения и воспроизводимость. Длины можно получить из последовательностей; настройки и причина остановки могут служить ковариатами для специального анализа, но здесь это контекст измерения, а не нейронный признак."),
    ("HDF5 attrs: payload, manifest_sha256", "Формы/dtype/контрольные суммы для проверки целостности; не модельные признаки."),
    ("ready.csv: historical_robust", "Историческая семейная целевая метка y. В X недопустима; все варианты family_id держать в одном split."),
]


def box(x, y, w, h, title, subtitle="", css="plain"):
    lines = [f'<g class="{css}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13"/>',
             f'<text x="{x+15}" y="{y+29}" class="boxtitle">{escape(title)}</text>']
    if subtitle:
        for i, line in enumerate(subtitle.split("|")):
            lines.append(f'<text x="{x+15}" y="{y+51+i*19}" class="sub">{escape(line)}</text>')
    return "".join(lines) + "</g>"


def arrow(d, css="path"):
    return f'<path class="{css}" d="{d}" marker-end="url(#arrow)"/>'


def make_diagram() -> str:
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1800 1240" role="img" aria-labelledby="title desc">
<title id="title">Декодер Qwen3 и реально сохранённые измерения EOS</title>
<desc id="desc">Сверху показан путь токена через 36 decoder blocks. Ниже один блок раскрыт на Q, K, V, RoPE, masked attention, остаточное сложение и gated MLP. Цветные r, a, u, m, h связаны с сохранёнными полями; серые промежуточные значения не сохранены.</desc>
<defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 Z" fill="#416177"/></marker></defs>
<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#183047}.heading{font-size:30px;font-weight:750}.section{font-size:22px;font-weight:700}.boxtitle{font-size:17px;font-weight:700}.sub{font-size:14px}.note{font-size:15px}.plain rect{fill:#f5f9fc;stroke:#718fa4;stroke-width:2}.internal rect{fill:#edf0f3;stroke:#8b949e;stroke-width:2}.saved rect{fill:#dff4e6;stroke:#2b8260;stroke-width:2}.rare rect{fill:#fff0d4;stroke:#b27820;stroke-width:2}.summary rect{fill:#e2eafa;stroke:#4667a3;stroke-width:2}.group{fill:#f9fbfd;stroke:#52718a;stroke-width:2;rx:20}.path{fill:none;stroke:#416177;stroke-width:2.6}.thin{fill:none;stroke:#718fa4;stroke-width:2;stroke-dasharray:6 5}.band{fill:#f0f5fa;stroke:none;rx:16}.tag{font-size:15px;font-weight:700}</style>
<rect width="1800" height="1240" fill="#fff"/>
<text x="40" y="49" class="heading">Один проход декодера Qwen3: вычисления и архив EOS</text>
<text x="40" y="78" class="note">Токены промпта обрабатываются вместе; затем каждый выбранный токен снова поступает на вход для следующего предсказания.</text>
<rect class="band" x="35" y="102" width="1730" height="143"/>''']
    for args in [
        (55,126,220,88,"Текст → токенизатор","prompt_ids [P] / затем ID ответа","saved"),
        (322,126,208,88,"Embedding","ID → вектор ширины 4096","internal"),
        (574,119,357,102,"Decoder blocks × 36","Один блок подробно ниже|r → attention → u → MLP → h","plain"),
        (977,126,186,88,"Final RMSNorm","после блока 35","internal"),
        (1206,126,180,88,"lm_head","логиты всего словаря","internal"),
        (1428,126,292,88,"Выбор следующего ID","greedy / sampling; top-20 и метрики","saved"),
    ]: parts.append(box(*args))
    for d in ("M275 170 H318","M530 170 H570","M931 170 H973","M1163 170 H1202","M1386 170 H1424"):
        parts.append(arrow(d))
    parts += ['<text x="40" y="286" class="section">Внутри одного блока ℓ: вычислительный путь (повторяется для ℓ = 0…35)</text>',
              '<rect class="group" x="35" y="307" width="1730" height="759"/>',
              '<text x="57" y="337" class="tag">1. Causal grouped-query self-attention</text>']
    for args in [
        (54,354,172,82,"r: вход блока","скаляры геометрии","saved"),
        (266,354,179,82,"RMSNorm","input_layernorm","internal"),
        (504,354,165,70,"q_proj","запросы Q","internal"),
        (504,437,165,70,"k_proj","ключи K","internal"),
        (504,520,165,70,"v_proj","значения V","internal"),
        (721,354,170,70,"Q: RMSNorm","q_norm по голове","internal"),
        (721,437,170,70,"K: RMSNorm","k_norm по голове","internal"),
        (944,355,184,146,"RoPE / YaRN","поворот Q, K|V не вращается","internal"),
        (1180,355,209,146,"Оценки Q·Kᵀ/√d","K/V из доступной истории|causal mask: без будущего","internal"),
        (1443,355,270,146,"softmax → Σ вес·V","32 Q, 8 K/V голов|4 Q на одну пару K/V","internal"),
        (1443,543,270,76,"Слияние голов","затем o_proj","internal"),
        (1195,543,194,76,"a: вклад внимания","геометрия: 402|raw: 18, выбранные","rare"),
        (942,543,188,76,"⊕: r + a","первый residual","internal"),
        (720,543,174,76,"u: после attention","только геометрия","saved"),
        (496,676,190,76,"RMSNorm","post_attention_layernorm","internal"),
        (757,676,235,76,"gate_proj → SiLU","параллельно up_proj","internal"),
        (1044,676,207,76,"⊙: произведение","gate × up","internal"),
        (1305,676,207,76,"down_proj → m","геометрия: 402|raw: 18, выбранные","rare"),
        (1305,835,207,76,"⊕: u + m","второй residual","internal"),
        (1008,835,229,76,"h: выход блока","геометрия/фазы: 402|векторы: выбранные","saved"),
    ]: parts.append(box(*args))
    for d in (
        "M226 394 H262","M445 394 H500","M445 394 H472 V472 H500","M445 394 H463 V555 H500",
        "M669 390 H717","M669 472 H717","M891 390 H940","M891 472 H917 V440 H940",
        "M669 555 H697 V322 H1570 V351",
        "M1128 428 H1176","M1389 428 H1439","M1578 501 V539",
        "M1443 581 H1393","M1195 581 H1134","M942 581 H898",
        "M135 436 V635 H1036 V622","M807 619 V655 H590 V672",
        "M686 714 H753","M992 714 H1040","M1251 714 H1301",
        "M1408 752 V831","M807 619 V801 H1400 V831",
        "M1305 873 H1241",
    ): parts.append(arrow(d))
    parts += [
        '<text x="60" y="789" class="tag">2. Позиционный gated MLP (одинаковая операция над каждым токеном)</text>',
        '<text x="60" y="954" class="note">Наблюдаемые хуки: r = pre input_layernorm; a = out o_proj; u = pre post_attention_layernorm;</text>',
        '<text x="60" y="979" class="note">m = out down_proj; h = out decoder block. ⊕ — сложение с residual; ⊙ — покоординатное умножение.</text>',
        '<text x="60" y="1004" class="note">Q/K/V, матрицы внимания, softmax и выходы отдельных голов — вычисления архитектуры, в HDF5 их нет.</text>',
        '<text x="40" y="1105" class="section">Что реально осталось в архиве</text>',
    ]
    for args in [
        (40,1123,409,77,"Зелёный: все 402 файла","13 скаляров геометрии на токен × блок","saved"),
        (466,1123,398,77,"Синий: сводки фаз","n, mean, M2 для geometry и h","summary"),
        (881,1123,414,77,"Янтарный: редкие векторы","h: якоря/sparse; h/a/m: 18 raw файлов","rare"),
        (1312,1123,449,77,"Серый: не сохранено","Q/K/V, веса/головы, полные потоки векторов","internal"),
    ]: parts.append(box(*args))
    parts.append('</svg>')
    return "\n".join(parts)


def make_html() -> str:
    categories = {"sequence": "Последовательности и текст", "output": "Выход и выбор токена", "geometry": "Геометрия блока", "phase": "Сводки фаз", "vector": "Выбранные векторы"}
    trs = []
    for r in ROWS:
        cells = [f'<span class="badge {r["family"]}">{categories[r["family"]]}</span><div class="name">{escape(r["name"])}</div><code>{escape(r["stored"])}</code>',
                 escape(r["kind"]), escape(r["shape"]), escape(r["where"]), escape(r["coverage"]), escape(r["use"]), escape(r["caveat"])]
        trs.append(f'<tr id="{r["id"]}" data-family="{r["family"]}">' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    excluded = "".join(f"<tr><th scope='row'><code>{escape(k)}</code></th><td>{escape(v)}</td></tr>" for k,v in EXCLUDED)
    return f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="data:,"><title>Атлас признаков EOS-корпуса</title>
<style>
:root{{--ink:#183047;--muted:#4d6575;--line:#d8e3ea;--bg:#f3f7fa}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Segoe UI,Arial,sans-serif}}main{{max-width:1700px;margin:auto;padding:28px 24px 80px}}h1{{font-size:clamp(2rem,4vw,3.5rem);line-height:1.08;margin:14px 0}}h2{{margin-top:2.4rem}}p{{max-width:90ch}}a{{color:#126080}}.lede{{font-size:1.13rem;color:#344f60}}.eyebrow{{color:#4667a3;font-weight:750;text-transform:uppercase;letter-spacing:.1em}}.panel{{background:white;border:1px solid var(--line);border-radius:16px;padding:20px;margin:22px 0;box-shadow:0 3px 16px #17344a0a}}.diagram{{overflow-x:auto}}.diagram img{{display:block;width:100%;min-width:1600px;height:auto}}.chips{{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}}button{{font:inherit;border:1px solid #b5c8d3;background:#fff;color:var(--ink);padding:8px 13px;border-radius:100px;cursor:pointer}}button[aria-pressed=true]{{background:#204d6a;color:white;border-color:#204d6a}}input{{font:inherit;padding:11px 14px;width:min(100%,560px);border:2px solid #91b3c8;border-radius:10px}}.tablewrap{{overflow-x:auto;border:1px solid var(--line);border-radius:13px}}table{{width:100%;border-collapse:collapse;background:white}}#atlas{{min-width:1260px}}th,td{{text-align:left;vertical-align:top;padding:13px;border-bottom:1px solid var(--line)}}thead th{{background:#e9f1f6;position:sticky;top:0;z-index:1}}tbody tr:hover{{background:#f8fbfd}}td:first-child{{min-width:265px}}.name{{font-weight:750;margin:6px 0}}code{{font:12px/1.55 Consolas,monospace;white-space:normal;overflow-wrap:anywhere}}.badge{{display:inline-block;font-size:12px;font-weight:750;padding:3px 8px;border-radius:40px}}.sequence{{background:#e8dcfa;color:#573b86}}.output{{background:#ffebd8;color:#8b4d19}}.geometry{{background:#dff4e6;color:#1e694a}}.phase{{background:#e2eafa;color:#365590}}.vector{{background:#fff0d4;color:#835313}}.small{{color:var(--muted);font-size:.94rem}}#excluded th{{width:43%}}.formula{{background:#eef5f8;padding:10px 13px;border-radius:8px;display:inline-block}}@media(max-width:700px){{main{{padding:18px 12px 60px}}.panel{{padding:14px}}h1{{margin-top:8px}}#excluded th{{width:48%}}}}
</style></head><body><main>
<div class="eyebrow">EOS-корпус · карта возможных входов предиктора</div><h1>Полный атлас признаков</h1>
<p class="lede">Что можно взять из 402 локальных записей, где это возникло в модели и чего эти числа <em>не</em> показывают. Таблица объединяет одинаковые измерения по слоям, токенам, рангам и фазам; разные преобразования показаны отдельно.</p>
<p><a href="README.md">Как работать с корпусом</a> · <a href="feature_catalog.html">Полная техническая опись полей</a> · <a href="model_map.svg">Открыть схему отдельно</a></p>
<section class="panel"><h2>Один проход модели</h2><p>Схема нарисована для <code>deepseek-ai/DeepSeek-R1-0528-Qwen3-8B</code>, ревизия <code>6e8885a6…</code> из манифеста корпуса: это decoder-only Qwen3 с 36 блоками. В ней есть вычисления, которых в HDF5 нет: они нужны, чтобы правильно понимать точку измерения <code>a</code> после <code>o_proj</code>.</p><p class="small">На узком экране прокрутите схему горизонтально или откройте SVG отдельно.</p><div class="diagram"><img src="model_map.svg" alt="Путь токена через embedding, 36 блоков Qwen3, attention, gated MLP, residual, norm и выбор токена; цвета показывают сохранённые и отсутствующие данные."></div><p class="small">Своя схема, адаптированная к данной модели и хукам, а не воспроизведение рисунков 1–2 статьи <a href="https://papers.neurips.cc/paper/7181-attention-isall-you-need.pdf">Attention Is All You Need</a>. Детали Qwen3 сверены с <a href="https://github.com/huggingface/transformers/blob/v5.13.0/src/transformers/models/qwen3/modeling_qwen3.py">реализацией Transformers 5.13.0</a> и <a href="https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B/blob/main/config.json">конфигурацией checkpoint</a>; фактические хуки и запись — <code>C:/Dev/AIMO-kaggle-collection/research/_collector.py</code> и <code>_activation_store.py</code>.</p></section>
<section class="panel"><h2>Как читать формы и фазы</h2><p><strong>P</strong> — длина промпта, <strong>G</strong> — число выбранных токенов продолжения. 36 — блоки, 4096 — координаты скрытого вектора. <strong>Q</strong> — токены условия внутри промпта; <strong>R/A</strong> — содержательные токены до/после подтверждённого маркера; если граница не подтверждена, используется <strong>G_unsegmented</strong>. Служебные и пустые при декодировании токены исключены из фазовых сводок.</p><p class="formula">n = число вошедших токенов; mean = среднее; M2 = сумма (x − mean)²; выборочная variance = M2 / (n − 1), только если n &gt; 1.</p><p class="small">Все случаи корпуса достигли EOS. Это условная выборка: выводы о моделях или ответах без EOS из неё не следуют. Сырые FP16 сохранены как <code>uint16</code> биты; перед арифметикой их нужно интерпретировать как FP16. Не включайте историческую метку в признаки.</p></section>
<section><h2>Кандидаты в признаки</h2><p>В таблице <strong>{len(ROWS)} строки</strong> вместо 138 технических пунктов старого каталога. Объединены повторения одной операции: например, семь квадратов длин в одной строке и шесть скалярных произведений в другой. Среднее и M2 не смешаны, поскольку отвечают на разные вопросы.</p>
<label for="search">Поиск по названию, месту, полю или смыслу</label><br><input id="search" type="search" placeholder="Например: attention, разброс, ответ, raw"><div class="chips"><button data-filter="all" aria-pressed="true">Все</button>''' + "".join(f'<button data-filter="{k}" aria-pressed="false">{v}</button>' for k,v in categories.items()) + '''</div><p id="count" aria-live="polite"></p>
<p class="small">Таблица на узком экране прокручивается горизонтально.</p><div class="tablewrap"><table id="atlas"><thead><tr><th>Семейство и поле</th><th>Вид</th><th>Форма простыми словами</th><th>Где возникает</th><th>Охват</th><th>Зачем предиктору</th><th>Важное ограничение</th></tr></thead><tbody>''' + "".join(trs) + '''</tbody></table></div></section>
<section class="panel"><h2>Служебные поля: что исключено из основной таблицы</h2><p>Эти поля нужны для адресации и проверки. Используйте их при загрузке и фильтрации; не объявляйте их измерениями нейронной сети. В специальном анализе отдельные настройки или длины могут быть ковариатами, если заранее определён момент предсказания.</p><div class="tablewrap"><table id="excluded"><thead><tr><th>Поля</th><th>Почему здесь</th></tr></thead><tbody>''' + excluded + '''</tbody></table></div><p>Для аудита каждого имени, подизмерения и атрибута оставлен <a href="feature_catalog.html">старый технический каталог</a> и его <a href="feature_catalog.csv">CSV</a>. Он содержит и служебные записи; главным читательским маршрутом служит эта страница.</p></section>
<script>const rows=[...document.querySelectorAll('#atlas tbody tr')],search=document.querySelector('#search'),buttons=[...document.querySelectorAll('button[data-filter]')],count=document.querySelector('#count');let filter='all';function update(){{const q=search.value.toLocaleLowerCase('ru');let n=0;for(const row of rows){{const ok=(filter==='all'||row.dataset.family===filter)&&row.textContent.toLocaleLowerCase('ru').includes(q);row.hidden=!ok;if(ok)n++}}count.textContent='Показано '+n+' из '+rows.length+' строк'}}search.addEventListener('input',update);for(const b of buttons)b.addEventListener('click',()=>{{filter=b.dataset.filter;for(const x of buttons)x.setAttribute('aria-pressed',String(x===b));update()}});update();</script></main></body></html>'''


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_map.svg").write_text(make_diagram(), encoding="utf-8")
    (OUT / "feature_atlas.html").write_text(make_html(), encoding="utf-8")
    print(f"{len(ROWS)} atlas rows -> {OUT / 'feature_atlas.html'}")


if __name__ == "__main__":
    main()
