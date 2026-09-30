"""Build the public EOS feature atlas, grouping manifest and model diagram."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

from _eos_atlas_page import grouping_manifest, make_html
from _eos_atlas_rows import ROWS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "eos-explorer"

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
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1800 1320" role="img" aria-labelledby="title desc">
<title id="title">Декодер Qwen3 и реально сохранённые измерения EOS</title>
<desc id="desc">Сверху показан путь токена через 36 decoder blocks. Ниже один блок раскрыт на Q, K, V, RoPE, masked attention, остаточное сложение и gated MLP: две параллельные линейные ветви, SiLU, покоординатное умножение, down projection и второй residual. Цветные r, a, u, m, h связаны с сохранёнными полями; серые промежуточные значения не сохранены.</desc>
<defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 Z" fill="#416177"/></marker></defs>
<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#183047}.heading{font-size:30px;font-weight:750}.section{font-size:22px;font-weight:700}.boxtitle{font-size:17px;font-weight:700}.sub{font-size:14px}.note{font-size:15px}.plain rect{fill:#f5f9fc;stroke:#718fa4;stroke-width:2}.internal rect{fill:#edf0f3;stroke:#8b949e;stroke-width:2}.saved rect{fill:#dff4e6;stroke:#2b8260;stroke-width:2}.rare rect{fill:#fff0d4;stroke:#b27820;stroke-width:2}.summary rect{fill:#e2eafa;stroke:#4667a3;stroke-width:2}.group{fill:#f9fbfd;stroke:#52718a;stroke-width:2;rx:20}.path{fill:none;stroke:#416177;stroke-width:2.6}.thin{fill:none;stroke:#718fa4;stroke-width:2;stroke-dasharray:6 5}.band{fill:#f0f5fa;stroke:none;rx:16}.tag{font-size:15px;font-weight:700}</style>
<rect width="1800" height="1320" fill="#fff"/>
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
              '<rect class="group" x="35" y="307" width="1730" height="830"/>',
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
        (496,715,190,76,"RMSNorm: z","z = RMSNorm(u) [D=4096]","internal"),
        (720,650,250,94,"gate_proj: слой W_gate","z [D=4096] → g [F=12288]","internal"),
        (1005,650,230,94,"SiLU(g) = g·σ(g)","гладкий кран координат","internal"),
        (720,775,250,94,"up_proj: слой W_up","z [D=4096] → v [F=12288]","internal"),
        (1260,770,220,98,"⊙: покоординатно","pᵢ = SiLU(gᵢ) · vᵢ|не матрица и не attention","internal"),
        (1510,770,210,98,"down_proj: W_down","линейный слой: p [F] → m [D]|геометрия: 402; raw: 18","rare"),
        (1510,925,210,76,"⊕: h = u + m","покоординатно: hᵢ = uᵢ + mᵢ","internal"),
        (1250,925,220,76,"h: выход блока","геометрия/фазы: 402|векторы: выбранные","saved"),
    ]: parts.append(box(*args))
    for d in (
        "M226 394 H262","M445 394 H500","M445 394 H472 V472 H500","M445 394 H463 V555 H500",
        "M669 390 H717","M669 472 H717","M891 390 H940","M891 472 H917 V440 H940",
        "M669 555 H697 V322 H1570 V351",
        "M1128 428 H1176","M1389 428 H1439","M1578 501 V539",
        "M1443 581 H1393","M1195 581 H1134","M942 581 H898",
        "M135 436 V635 H1036 V622","M807 619 H590 V711",
        "M686 753 H700 V697 H716","M686 753 H700 V822 H716",
        "M970 697 H1001","M1235 697 V819 H1256","M970 822 H1256",
        "M1480 819 H1506","M1615 868 V921","M894 619 H1740 V905 H1615 V921",
        "M1510 963 H1474",
    ): parts.append(arrow(d))
    parts += [
        '<text x="60" y="642" class="tag">2. MLP для каждого токена: две параллельные линейные ветви; позиции токенов здесь не смешиваются</text>',
        '<text x="60" y="1047" class="note">Один токен: z=RMSNorm(u); g=W_gate z; v=W_up z; p=SiLU(g) ⊙ v; m=W_down p; h=u+m.</text>',
        '<text x="60" y="1072" class="note">W_gate, W_up и W_down — обученные матрицы (линейные слои). Только attention выше смешивает разные позиции токенов.</text>',
        '<text x="60" y="1097" class="note">Хуки: u = pre post_attention_layernorm; m = out down_proj; h = out decoder block. gate/up, z и p в HDF5 не сохранены.</text>',
        '<text x="40" y="1178" class="section">Что реально осталось в архиве</text>',
    ]
    for args in [
        (40,1196,409,77,"Зелёный: все 402 файла","13 скаляров геометрии на токен × блок","saved"),
        (466,1196,398,77,"Синий: сводки фаз","n, mean, M2 для geometry и h","summary"),
        (881,1196,414,77,"Янтарный: редкие векторы","h: якоря/sparse; h/a/m: 18 raw файлов","rare"),
        (1312,1196,449,77,"Серый: не сохранено","Q/K/V, веса/головы, полные потоки векторов","internal"),
    ]: parts.append(box(*args))
    parts.append('</svg>')
    return "\n".join(parts)



def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_map.svg").write_text(make_diagram(), encoding="utf-8")
    (OUT / "grouping_manifest.json").write_text(json.dumps(grouping_manifest(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "feature_atlas.html").write_text(make_html(), encoding="utf-8")
    print(f"{len(ROWS)} atlas rows -> {OUT / 'feature_atlas.html'}")


if __name__ == "__main__":
    main()
