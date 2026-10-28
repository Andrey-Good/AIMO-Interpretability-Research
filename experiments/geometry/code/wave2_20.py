"""Exp 20, wave 2 (PLAN-19-waves.md): the stages whose content depends on wave 1 (screen19 + models19), on one model's labels.
1. Backbone, by the rule written before the run: the best R variant (by |auc_nrb_s - 0.5|, the source-controlled measure, among
   the alive R / path-memory families, features defined for >= 90% of tasks) if such a family is alive in screen19; otherwise the
   answer moment (the only input that carried over from DeepSeek, exp 18).
2. Pair screen: [backbone, f] against [backbone]; if the backbone is not the moment, also [backbone, moment, f] against
   [backbone, moment]. Candidates: every feature of the alive families + the DeepSeek candidates (R8 without math signs, W,
   f1, f2, f3, moment, length). Models lr2 and gb2, 5-fold CV x 3 (as exp 17). Null: all candidate rows permuted jointly (10 copies),
   best-of-N gain of each copy -> p for the real best (exp 17 rule).
3. Confirmation of the 10 best of each screen with every model type (gb1 gb2 gb3 lr2 lr1), 5-fold CV x 20, 95% CI of dLL;
   once on the base as screened and once with length and task source added to the base ('+ctrl'): the task source (text_ vs
   src_) and the length both separate much on Qwen (exp 19), a candidate must add more than they do.
4. L1 on all features of the alive families (lr1, C inside the folds) + 10 runs on permuted labels.
5. Only for an R-like backbone: inside its risk zone (top share as DeepSeek's zone), AUC of the moment and of the confirmed best.
6. Organizer-style labels (threshold 0.10): AUC of the confirmed models' out-of-fold predictions on org nonrobust vs robust, and
   the same sets trained on the org soft target (1 - org_score_0.10).
usage: wave2_20.py <tab_dir> <labels.csv> <org.csv> <screen_prefix> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models19 as M
from sklearn.metrics import roc_auc_score

R_FAMILIES = ("01A память пути (R_w, MSD)", "12б без знаков", "R8 полная размерность / сырой", "04 части R8, кластеры медл. пути",
              "12 мусорные токены")
DS_CANDIDATES = ("R8_noop_ph", "W_mean", "f1", "f2", "f3", "af_final_first_rel", "loglen")
DS_ZONE_SHARE = 63 / 209                     # DeepSeek: 63 of 209 tasks have R8 > 2.19


def screen(d, base_cols, cands, models=("lr2", "gb2"), reps=3, perm=None):
    """gain in LL of [base, f] over [base] for every candidate f; perm: permutation applied to every candidate row"""
    e = dict(d); e["reps"] = reps
    B = np.column_stack([M.feat(d, c) for c in base_cols])
    jobs = {f"base | {m}": ([B], m, False) for m in models}
    for f in cands:
        x = M.feat(d, f); x = x[perm] if perm is not None else x
        for m in models:
            jobs[f"{f} | {m}"] = ([np.c_[B, x]], m, False)
    P = M.oof(e, jobs); ll = {k: M.report(d, p)["ll"] for k, p in P.items()}
    return {(f, m): ll[f"{f} | {m}"] - ll[f"base | {m}"] for f in cands for m in models}


def main(tab, lab_csv, org_csv, sp, out):
    t0 = time.time(); d = M.load(tab, lab_csv); d["reps"] = 20
    fams = json.load(open(sp + "_families.json", encoding="utf-8"))["families"]
    feats = list(csv.DictReader(open(sp + "_features.csv", encoding="utf-8")))
    alive = [f for f, s in fams.items() if s["alive"]]; res = {"alive_families": alive}
    # 1. backbone
    r_alive = [f for f in alive if f in R_FAMILIES]
    rows = [r for r in feats if r["family"] in r_alive and float(r["nan_share"]) <= 0.10 and r["auc_nrb_s"] not in ("", "nan")]
    if rows:
        bb = max(rows, key=lambda r: abs(float(r["auc_nrb_s"]) - 0.5))["feature"]
    else:
        bb = "af_final_first_rel"
    res["backbone"] = bb; print("alive:", alive, "| backbone:", bb, flush=True)
    c = float(np.average(d["soft"], weights=d["W"])); const = np.full(d["n"], c)
    # 2. pair screens
    cands = [r["feature"] for r in feats if r["family"] in alive] + [x for x in DS_CANDIDATES]
    cands = [x for i, x in enumerate(cands) if x not in cands[:i] and x != bb and np.isfinite(M.feat(d, x)).mean() >= 0.7]
    bases = {"pair": [bb]}
    if bb != "af_final_first_rel":
        bases["triple"] = [bb, "af_final_first_rel"]
    res["screens"] = {}
    for bn, bc in bases.items():
        cs = [x for x in cands if x not in bc]
        real = screen(d, bc, cs); rng = np.random.default_rng(11); nulls = []
        for k in range(10):
            g = screen(d, bc, cs, perm=rng.permutation(d["n"])); nulls.append({m: min(v for (f, mm), v in g.items() if mm == m) for m in ("lr2", "gb2")})
        out_s = {}
        for m in ("lr2", "gb2"):
            gains = sorted(((v, f) for (f, mm), v in real.items() if mm == m))
            best = gains[0][0]; nb = [n[m] for n in nulls]
            out_s[m] = dict(best=[(f, round(v, 4)) for v, f in gains[:15]], null_best=[round(x, 4) for x in nb],
                            p_best=float((1 + sum(x <= best for x in nb)) / (1 + len(nb))))
            print("screen %s %s: best %s | null best %s | p %.3f" % (bn, m, out_s[m]["best"][:5], out_s[m]["null_best"], out_s[m]["p_best"]), flush=True)
        res["screens"][bn] = out_s
    # 3. confirmation of the 10 best of each screen, every model type
    res["confirm"] = {}
    for bn, bc in list(bases.items()) + [(k + "+ctrl", v + ["loglen", "src"]) for k, v in bases.items()]:
        top = []
        for m in ("lr2", "gb2"):
            top += [f for f, _ in res["screens"][bn.replace("+ctrl", "")][m]["best"][:10] if f not in top]
        jobs = {}
        for f in [None] + top[:10]:
            X = np.column_stack([M.feat(d, x) for x in bc + ([f] if f else [])])
            for m in M.MODELS:
                jobs[f"{'base' if f is None else f} | {m}"] = ([X], m, False)
        P = M.oof(d, jobs)
        for k, p in P.items():
            mname = k.split(" | ")[1]; r = M.report(d, p, {"const": const, "base": P[f"base | {mname}"]})
            res["confirm"][f"{bn}: {k}"] = r
            print("confirm %-6s %-44s %s" % (bn, k, r), flush=True)
    # 4. L1 on all alive features
    al = [r["feature"] for r in feats if r["family"] in alive and np.isfinite(M.feat(d, r["feature"])).mean() >= 0.7]
    if al:
        X = np.column_stack([M.feat(d, x) for x in al]); p = M.oof(d, {"l1 alive": ([X], "lr1", False)})["l1 alive"]
        res["l1_alive"] = dict(n_features=len(al), report=M.report(d, p, {"const": const}), null_ll=M.null_runs(d, [X], "lr1", False, n=10))
        print("l1 on %d alive features:" % len(al), res["l1_alive"], flush=True)
    # 5. zone (R-like backbone only)
    if rows:
        b = M.feat(d, bb); up = float(next(r["auc_nrb_s"] for r in feats if r["feature"] == bb)) >= 0.5   # risk side of the backbone
        z = b > np.nanquantile(b, 1 - DS_ZONE_SHARE) if up else b < np.nanquantile(b, DS_ZONE_SHARE)
        top = [f for f, _ in res["screens"]["pair"]["lr2"]["best"][:3]]
        h = d["hard"]; m = (h >= 0) & z
        if m.sum() and len(set(h[m])) == 2:
            res["zone"] = {f: round(roc_auc_score(h[m & np.isfinite(M.feat(d, f))], M.feat(d, f)[m & np.isfinite(M.feat(d, f))]), 3)
                           for f in ["af_final_first_rel"] + top}
            print("zone AUC:", res["zone"], flush=True)
    # 6. organizer-style labels
    O = {r["task_id"]: r for r in csv.DictReader(open(org_csv, encoding="utf-8"))}
    oh = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[t]["org_hard_0.10"]] for t in d["ids"]])
    os_ = np.array([1 - float(O[t]["org_score_0.10"]) for t in d["ids"]]); mo = oh >= 0
    e = dict(d); e["soft"], e["W"] = os_, np.ones(d["n"]); e["strat"] = np.where(oh == -1, 2, oh)
    res["org"] = {}
    for bn, bc in bases.items():
        for f in [None] + [res["screens"][bn]["lr2"]["best"][0][0]]:
            X = np.column_stack([M.feat(d, x) for x in bc + ([f] if f else [])])
            for m in ("gb1", "gb2", "lr2"):
                p_ours = M.oof(d, {"x": ([X], m, False)})["x"]; p_org = M.oof(e, {"x": ([X], m, False)})["x"]
                key = f"{bn}: {'base' if f is None else f} | {m}"
                res["org"][key] = dict(auc_org_of_ours_model=round(roc_auc_score(oh[mo], p_ours[mo]), 3),
                                       auc_org_trained_on_org=round(roc_auc_score(oh[mo], p_org[mo]), 3))
                print("org", key, res["org"][key], flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved", out, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
