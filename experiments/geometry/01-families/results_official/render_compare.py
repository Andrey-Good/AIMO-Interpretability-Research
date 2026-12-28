import os
import json, textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = json.load(open("compare_labels.json", encoding="utf-8"))
ds = {("Нейросеть DeepSets: шаги рассуждения, слой 36", "ours"): "ds_steps36_inj0.json", ("Нейросеть DeepSets: шаги рассуждения, слой 36", "org"): "dsoff_steps36.json",
      ("Нейросеть DeepSets: путь по слоям, 512 токенов", "ours"): "ds_tokvert_inj0.json", ("Нейросеть DeepSets: путь по слоям, 512 токенов", "org"): "dsoff_tokvert.json"}
for (n, t), f in ds.items():
    C.setdefault(n, {})[t] = json.load(open(f, encoding="utf-8"))
rows = []
for name, d in C.items():
    o, g = d["ours"], d["org"]
    rows.append([name, f'{o["auc_hard"]:.2f}', f'{g["auc_hard"]:.2f}'])
fig = plt.figure(figsize=(12, 8.2)); ax = fig.add_axes([0.03, 0.40, 0.94, 0.52]); ax.axis("off")
head = ["Модель (одна и та же, вложенная 5-fold проверка)", "AUC: наши метки\n197 задач, 13 неустойчивых", "AUC: метки организаторов\n59 задач, 43 неустойчивых"]
t = ax.table(cellText=rows, colLabels=head, loc="upper center", cellLoc="center", colWidths=[0.52, 0.24, 0.24])
t.auto_set_font_size(False); t.set_fontsize(11.5); t.scale(1, 2.1)
for (r, c), cell in t.get_celld().items():
    if r == 0:
        cell.set_facecolor("#2f3b52"); cell.set_text_props(color="white", weight="bold", fontsize=10.5); cell.set_height(cell.get_height() * 2.0)
    elif c == 0:
        cell._loc = "left"; cell.PAD = 0.02
    else:
        v = float(cell.get_text().get_text())
        cell.set_facecolor("#cfe8d4" if v >= 0.75 else "#f6e3b4" if v >= 0.62 else "#f4c7c3")
txt = ("AUC 0.5 — угадывание, 1.0 — идеальное разделение. При 16 устойчивых против 43 неустойчивых случайный признак даёт AUC 0.5 ± 0.09, "
       "так что значения 0.4–0.65 на метках организаторов неотличимы от угадывания. "
       "Вход моделей — внутренние состояния DeepSeek-R1-0528-Qwen3-8B на одном её решении каждой задачи (сохранены все 36 слоёв для каждого токена). "
       "Из них считаются признаки формы «пути» мысли: длина ответа; R_w8 — насколько далёкие части рассуждения отличаются друг от друга по сравнению с дрожанием соседних токенов (последний слой); "
       "семейство A — память и размах блуждания на разных масштабах; D — как шаги рассуждения приближаются к итоговому ответу; E — как слои меняют состояние при вычислении одного токена (логит-линза). "
       "Модели: логистическая регрессия и неглубокий градиентный бустинг (глубина 2–3) над этими числами; DeepSets — маленькая нейросеть, которая прогоняет каждый шаг или токен через двухслойную сеть, усредняет и берёт максимум, затем двухслойная голова. "
       "Проверяется, предсказывает ли модель метку устойчивости задачи: гиперпараметры подбираются только внутри обучающих фолдов, повторённая 5-кратная кросс-проверка, метрика — AUC на отложенных задачах. "
       "Одинаковые модели и код, меняются только метки.")
fig.text(0.03, 0.40, "\n".join(textwrap.wrap(txt, 155)), fontsize=10, va="top")
fig.suptitle("Одни и те же модели на наших метках и на метках организаторов", fontsize=14, weight="bold", y=0.98)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "experiments", "geometry", "01-families", "labels_ours_vs_org.png"), dpi=150, bbox_inches="tight")
print("saved")
