"""Main model of the geometry branch (since 27.10, exp 11): boosting of depth-2 trees on two inputs.
- R8: slow-variance share of the layer-36 path (8-token blocks) = features._slow_ratio(proj36[keep36], 8) from a g*.npz;
- moment: share of <think> before the final \\boxed answer first appears in it (feats10.answer_feats -> final_first_rel).
Depth 2 lets a tree say "R8 high AND answer late"; stumps only add the two effects. Missing moment (no </think> or \\boxed) is
kept as NaN, the boosting routes it on its own.
usage:
  main_model.py fit <f209_plus.csv> <f10.csv> <geom_dir> <logits_dir> <out_dir>
      out-of-fold check (5-fold x 20, as in 11), fixed list of neighbouring settings (reported, not selected),
      recomputes both inputs from raw files for 10 tasks (same code path as predict), fits on all 209 tasks, saves the model
  main_model.py predict <model.pkl> <g.npz> <t.npz> [<g.npz> <t.npz> ...]
      probability that the task is nonrobust; t.npz = x7k-logits-top20 file whose meta has generated_text"""
import csv, json, os, pickle, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import HistGradientBoostingClassifier

PARAMS = dict(max_depth=2, max_iter=80, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
INPUTS = ("R8", "moment")


def fit_main(X, y, w, **kw):
    """soft target as two weighted copies of every task (as r8_anatomy.stumps); returns predict(X) -> P(nonrobust)"""
    m = HistGradientBoostingClassifier(**{**PARAMS, **kw})
    m.fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[y * w, (1 - y) * w])
    return m


def inputs(g_npz, generated_text):
    """the two inputs for one task, from its geometry npz and its generated text"""
    from features import _slow_ratio
    from feats10 import answer_feats
    z = np.load(g_npz)
    r8 = _slow_ratio(z["proj36"].astype(np.float64)[z["keep36"]], 8)
    return np.array([r8, answer_feats(generated_text)["final_first_rel"]], dtype=float)


def text_of(t_npz):
    return json.loads(str(np.load(t_npz, allow_pickle=True)["meta"]))["generated_text"]


def fit_cmd(f209, f10, gdir, tdir, out):
    import eval_geom as E
    from r8_anatomy import oof
    from sklearn.metrics import roc_auc_score
    L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    ids, names, X0 = E.load(f209, L); hard, soft, W, _ = E.targets(ids, L)
    strat = np.where(hard == -1, 2, hard); LN = X0[:, names.index("loglen")]; R8 = X0[:, names.index("A36_R_w8")]
    F = {r["task_id"]: r for r in csv.DictReader(open(f10, encoding="utf-8"))}
    MO = np.array([float(F[t]["final_first_rel"]) if F[t]["final_first_rel"] not in ("", "nan") else np.nan for t in ids])
    X = np.c_[R8, MO]; zone = R8 > 2.19; m = hard >= 0; thr = float(np.average(soft, weights=W))
    task_ll = lambda p: -W * (soft * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - soft) * np.log(np.clip(1 - p, 1e-4, 1)))
    B = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    stump = lambda A, y, w: (lambda mm: (lambda Bx: mm.predict_proba(Bx)[:, 1]))(fit_main(A, y, w, max_depth=1))

    def report(p, lb=None):
        l = task_ll(p); a = p >= thr; pn = np.sort(p[hard == 1])[::-1]
        r = dict(ll=round(l.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], p[m]), 3), auc_zone=round(roc_auc_score(hard[zone & m], p[zone & m]), 3),
                 TP=int((a & (hard == 1)).sum()), FN=int((~a & (hard == 1)).sum()), FP=int((a & (hard == 0)).sum()), TN=int((~a & (hard == 0)).sum()),
                 FP_at_TP10=int((p[hard == 0] >= pn[9]).sum()))
        r["BA"] = round((r["TP"] / (r["TP"] + r["FN"]) + r["TN"] / (r["TN"] + r["FP"])) / 2, 3)
        if lb is not None:
            d = l - lb; bs = d[B].sum(1) / W[B].sum(1)
            r["dll_vs_old"] = round(d.sum() / W.sum(), 4); r["ci"] = [round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
        return r

    t0 = time.time(); res = dict(threshold=thr, params=PARAMS, inputs=INPUTS)
    p_old = oof(np.c_[LN, R8], soft, W, strat, stump, 20)[0]; lb = task_ll(p_old)
    res["old_main_stumps_len_R8"] = report(p_old)
    p_new = oof(X, soft, W, strat, lambda A, y, w: (lambda mm: (lambda Bx: mm.predict_proba(Bx)[:, 1]))(fit_main(A, y, w)), 20)[0]
    res["main_depth2_R8_moment"] = report(p_new, lb)
    print("old", res["old_main_stumps_len_R8"], "\nnew", res["main_depth2_R8_moment"], flush=True)
    # neighbouring settings: reported to show the result is not a knife edge; the main model keeps PARAMS
    res["neighbours"] = {}
    for kw in (dict(max_iter=40), dict(max_iter=160), dict(learning_rate=0.1), dict(learning_rate=0.025, max_iter=160),
               dict(min_samples_leaf=10), dict(min_samples_leaf=40), dict(l2_regularization=0.0), dict(max_depth=3)):
        p = oof(X, soft, W, strat, lambda A, y, w, kw=kw: (lambda mm: (lambda Bx: mm.predict_proba(Bx)[:, 1]))(fit_main(A, y, w, **kw)), 20)[0]
        res["neighbours"][json.dumps(kw)] = report(p, lb); print(kw, res["neighbours"][json.dumps(kw)], flush=True)
    # the predict path must give the same inputs as the training table
    idx = {r["task_id"]: r["i"] for r in json.load(open(r"A:\Datasets\AIMO\x7k-meta\index.json"))}
    chk = []
    for j in np.random.default_rng(0).choice(len(ids), 10, replace=False):
        i = idx[ids[j]]; v = inputs(os.path.join(gdir, "g%03d.npz" % i), text_of(os.path.join(tdir, "t%03d.npz" % i)))
        chk.append([abs(v[0] - X[j, 0]), 0.0 if (np.isnan(v[1]) and np.isnan(X[j, 1])) else abs(v[1] - X[j, 1])])
    res["predict_path_max_abs_diff"] = dict(R8=float(np.max(np.array(chk)[:, 0])), moment=float(np.nanmax(np.array(chk)[:, 1])))
    print("predict path vs table:", res["predict_path_max_abs_diff"], flush=True)
    model = fit_main(X, soft, W)
    os.makedirs(out, exist_ok=True)
    pickle.dump(dict(model=model, params=PARAMS, inputs=INPUTS, threshold=thr, labels=E.LAB, n_train=len(ids),
                     trained=time.strftime("%Y-%m-%d %H:%M")), open(os.path.join(out, "main_model.pkl"), "wb"))
    p_fit = model.predict_proba(X)[:, 1]
    with open(os.path.join(out, "main_predictions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id", "label", "R8", "moment", "p_oof", "p_fit_all", "p_oof_old_len_R8"])
        for t, h, x, po, pf, pl in zip(ids, hard, X, p_new, p_fit, p_old):
            w.writerow([t, {1: "nonrobust", 0: "robust", -1: "band"}[h], round(x[0], 4), "" if np.isnan(x[1]) else round(x[1], 4),
                        round(po, 4), round(pf, 4), round(pl, 4)])
    json.dump(res, open(os.path.join(out, "main_model.json"), "w"), indent=1)
    print("saved %s  %.0fs" % (out, time.time() - t0))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit_cmd(*sys.argv[2:7])
    elif sys.argv[1] == "predict":
        art = pickle.load(open(sys.argv[2], "rb")); pairs = sys.argv[3:]
        for g, t in zip(pairs[::2], pairs[1::2]):
            x = inputs(g, text_of(t)); p = art["model"].predict_proba(x[None])[0, 1]
            print("%s  R8 %.4f  moment %s  P(nonrobust) %.3f  %s" % (os.path.basename(g), x[0], "nan" if np.isnan(x[1]) else "%.3f" % x[1], p,
                                                                     "ALARM" if p >= art["threshold"] else "ok"))
