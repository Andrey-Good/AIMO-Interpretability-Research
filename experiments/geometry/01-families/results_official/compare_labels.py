import os
import sys, json, re, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "experiments", "geometry", "code"))
import eval_geom as E
models = [("Длина ответа (логрегрессия)", "lr", r"^loglen$"),
          ("Гладкость R_w8, слой 36 (логрегрессия)", "lr1", r"^A36_R_w8$"),
          ("Длина + R_w8 (логрегрессия)", "lr", r"^(loglen|A36_R_w8)$"),
          ("Семейство A, слой 36 (бустинг)", "gb", r"^(loglen|A36_.*)$"),
          ("Семейство D, слой 36 (логрегрессия)", "lr", r"^(loglen|D36_.*)$"),
          ("Путь по слоям E, логит-линза (бустинг)", "gb", r"^(loglen|E_(llm|llt|declayer)_.*)$")]
out = {}
for tag, lab in (("ours", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021", "labels_final.json")), ("org", "labels_official.json")):
    labels = {r["task_id"]: r for r in json.load(open(lab, encoding="utf-8"))["rows"]}
    ids, names, X = E.load("f197_real.csv", labels); hard, soft, W, drop = E.targets(ids, labels)
    strat = np.where(hard == -1, 2, hard)
    for name, kind, rx in models:
        cols = [j for j, k in enumerate(names) if re.search(rx, k) and np.nanstd(X[:, j]) > 0 and np.mean(np.isnan(X[:, j])) < 0.3]
        def mk(c, kind=kind, cols=cols):
            def fit(A, y, w):
                f = E.fit_gb(A[:, cols], y, w, c[0], c[1]) if kind == "gb" else E.fit_lr(A[:, cols], y, w, c)
                return lambda B: f(B[:, cols])
            return fit
        grid = [(2, 50), (2, 150), (3, 50), (3, 150)] if kind == "gb" else [0.01, 0.03, 0.1, 0.3, 1.0]
        res, *_ = E.cv_eval(X, soft, W, hard, strat, lambda Xtr: [(str(g), mk(g)) for g in grid], reps=10)
        out.setdefault(name, {})[tag] = dict(res, n=len(ids), n_pos=int((hard == 1).sum()))
        print(tag, name, {k: round(v, 3) for k, v in res.items()}, flush=True)
json.dump(out, open("compare_labels.json", "w"), indent=1, ensure_ascii=False)
