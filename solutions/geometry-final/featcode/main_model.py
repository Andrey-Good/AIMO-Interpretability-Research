"""Main model of the geometry branch (since 27.10, exp 11): boosting of depth-2 trees on two inputs.
Since 28.10 (Andrey's decision after 12b/15/16): an ensemble over the 8 block-border offsets. R8 moves by ~0.3% when the
8-token blocks start at token s = 0..7, yet one model's log-loss jumps by +-0.01; so 8 models are fitted, model s on R8 of
offset s, and the probability is their mean.
Since 29.10 (Andrey's decision after exp 24): R8 without math-operator tokens (+ - * / = ^ _ < > | ~, mathop12.R8_noop_off*).
- R8 at offset s: slow-variance share of the layer-36 path = features._slow_ratio(P[s:], 8), P = proj36 of the generated tokens
  kept by keep36 and not math operators, from a g*.npz (an old pkl with inputs ("R8", ...) uses all tokens);
- moment: share of <think> before the final \\boxed answer first appears in it (feats10.answer_feats -> final_first_rel).
Depth 2 lets a tree say "R8 high AND answer late"; stumps only add the two effects. Missing moment (no </think> or \\boxed) is
kept as NaN, the boosting routes it on its own.
usage:
  main_model.py fit <f209_plus.csv> <f10.csv> <f12b.csv> <geom_dir> <logits_dir> <out_dir>   (f12b: R8_off0..7, R8_noop_off0..7)
      out-of-fold check (5-fold x 20, as in 11), fixed list of neighbouring settings (reported, not selected),
      recomputes both inputs from raw files for 10 tasks (same code path as predict), fits on all 209 tasks, saves the model
  main_model.py predict <model.pkl> <g.npz> <t.npz> [<g.npz> <t.npz> ...]
      probability that the task is nonrobust; t.npz = x7k-logits-top20 file whose meta has generated_text"""
import csv, json, os, pickle, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import HistGradientBoostingClassifier

PARAMS = dict(max_depth=2, max_iter=80, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
INPUTS = ("R8 without math operators", "moment")
OFFSETS = 8


def fit_main(X, y, w, **kw):
    """soft target as two weighted copies of every task (as r8_anatomy.stumps); returns predict(X) -> P(nonrobust)"""
    m = HistGradientBoostingClassifier(**{**PARAMS, **kw})
    m.fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[y * w, (1 - y) * w])
    return m


_OPS = []


def _mathop():
    """vocabulary mask of math-operator tokens (as mathop12 / junk12.kind_of)"""
    if not _OPS:
        from mathop12 import vocab
        from junk12 import KINDS
        _OPS.append(vocab()[0] == KINDS.index("mathop"))
    return _OPS[0]


def inputs(g_npz, generated_text, noop=True):
    """the two inputs for one task, from its geometry npz and its generated text (noop=False: R8 on all tokens, old model)"""
    from features import _slow_ratio
    from feats10 import answer_feats
    z = np.load(g_npz); P = z["proj36"].astype(np.float64); keep = z["keep36"].copy()
    if noop:
        gid = z["ids"][z["roles"] == 1]; n = min(len(P), len(gid)); P, keep = P[:n], keep[:n] & ~_mathop()[gid[:n]]
    Pk = P[keep]
    r8 =[_slow_ratio(Pk[s:], 8) for s in range(OFFSETS)]
    return np.array(r8 + [answer_feats(generated_text)["final_first_rel"]], dtype=float)   # R8 at offsets 0..7, moment


def predict_ens(models, X8):
    """X8: rows = tasks, columns = R8 at offsets 0..7 and the moment -> mean probability of the 8 offset models"""
    X8 = np.atleast_2d(X8)
    return np.mean([m.predict_proba(np.c_[X8[:, s], X8[:, OFFSETS]])[:, 1] for s, m in enumerate(models)], 0)


def text_of(t_npz):
    return json.loads(str(np.load(t_npz, allow_pickle=True)["meta"]))["generated_text"]


def fit_cmd(f209, f10, f12b, gdir, tdir, out):
    import eval_geom as E
    from r8_anatomy import oof
    from sklearn.metrics import roc_auc_score
    L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    ids, names, X0 = E.load(f209, L); hard, soft, W, _ = E.targets(ids, L)
    strat = np.where(hard == -1, 2, hard); LN = X0[:, names.index("loglen")]; R8 = X0[:, names.index("A36_R_w8")]
    F = {r["task_id"]: r for r in csv.DictReader(open(f10, encoding="utf-8"))}
    MO = np.array([float(F[t]["final_first_rel"]) if F[t]["final_first_rel"] not in ("", "nan") else np.nan for t in ids])
    G = {r["task_id"]: r for r in csv.DictReader(open(f12b, encoding="utf-8"))}
    R8a = np.array([[float(G[t]["R8_off%d" % s]) for s in range(OFFSETS)] for t in ids]); assert np.allclose(R8a[:, 0], R8, atol=1e-4)
    R8o = np.array([[float(G[t]["R8_noop_off%d" % s]) for s in range(OFFSETS)] for t in ids])
    X = np.c_[R8o[:, 0], MO]; X8 = np.c_[R8o, MO]; zone = R8 > 2.19; m = hard >= 0; thr = float(np.average(soft, weights=W))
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
    gb = lambda kw={}: (lambda A, y, w: (lambda mm: (lambda Bx: mm.predict_proba(Bx)[:, 1]))(fit_main(A, y, w, **kw)))
    P8 = lambda kw={}: [oof(np.c_[R8o[:, s], MO], soft, W, strat, gb(kw), 20)[0] for s in range(OFFSETS)]
    p_one = oof(X, soft, W, strat, gb(), 20)[0]; res["offset0_only"] = report(p_one, lb)
    p_prev = np.mean([oof(np.c_[R8a[:, s], MO], soft, W, strat, gb(), 20)[0] for s in range(OFFSETS)], 0)
    res["previous_main_R8_all_tokens_moment"] = report(p_prev, lb)
    each = P8(); p_new = np.mean(each, 0); res["main_depth2_R8noop_moment"] = report(p_new, lb)
    res["main_vs_previous_main"] = report(p_new, task_ll(p_prev))
    res["single_offset_ll"] = [report(p)["ll"] for p in each]
    print("old stumps", res["old_main_stumps_len_R8"], "\nprevious main (all tokens)", res["previous_main_R8_all_tokens_moment"],
          "\noffset 0 only", res["offset0_only"], "\nnew (8 offsets)", res["main_depth2_R8noop_moment"],
          "\nnew vs previous main", res["main_vs_previous_main"], "\nsingle offsets ll", res["single_offset_ll"], flush=True)
    # neighbouring settings: reported to show the result is not a knife edge; the main model keeps PARAMS
    res["neighbours"] = {}
    for kw in (dict(max_iter=40), dict(max_iter=160), dict(learning_rate=0.1), dict(learning_rate=0.025, max_iter=160),
               dict(min_samples_leaf=10), dict(min_samples_leaf=40), dict(l2_regularization=0.0), dict(max_depth=3)):
        p = np.mean(P8(kw), 0)
        res["neighbours"][json.dumps(kw)] = report(p, lb); print(kw, res["neighbours"][json.dumps(kw)], flush=True)
    # the predict path must give the same inputs as the training table
    idx = {r["task_id"]: r["i"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    chk = []
    for j in np.random.default_rng(0).choice(len(ids), 10, replace=False):
        i = idx[ids[j]]; v = inputs(os.path.join(gdir, "g%03d.npz" % i), text_of(os.path.join(tdir, "t%03d.npz" % i)))
        chk.append([np.abs(v[:OFFSETS] - X8[j, :OFFSETS]).max(), 0.0 if (np.isnan(v[-1]) and np.isnan(X8[j, -1])) else abs(v[-1] - X8[j, -1])])
    res["predict_path_max_abs_diff"] = dict(R8=float(np.max(np.array(chk)[:, 0])), moment=float(np.nanmax(np.array(chk)[:, 1])))
    print("predict path vs table:", res["predict_path_max_abs_diff"], flush=True)
    models = [fit_main(np.c_[R8o[:, s], MO], soft, W) for s in range(OFFSETS)]
    os.makedirs(out, exist_ok=True)
    pickle.dump(dict(models=models, offsets=OFFSETS, params=PARAMS, inputs=INPUTS, threshold=thr, labels=E.LAB, n_train=len(ids),
                     trained=time.strftime("%Y-%m-%d %H:%M")), open(os.path.join(out, "main_model.pkl"), "wb"))
    p_fit = predict_ens(models, X8)
    with open(os.path.join(out, "main_predictions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["task_id", "label", "R8", "R8_noop", "R8_noop_mean_offsets", "moment", "p_oof", "p_fit_all", "p_oof_offset0_only",
                    "p_oof_previous_main", "p_oof_old_len_R8"])
        for t, h, r, x, x8, po, pf, p1, pp, pl in zip(ids, hard, R8, X, X8, p_new, p_fit, p_one, p_prev, p_old):
            w.writerow([t, {1: "nonrobust", 0: "robust", -1: "band"}[h], round(r, 4), round(x[0], 4), round(x8[:OFFSETS].mean(), 4),
                        "" if np.isnan(x[1]) else round(x[1], 4), round(po, 4), round(pf, 4), round(p1, 4), round(pp, 4), round(pl, 4)])
    json.dump(res, open(os.path.join(out, "main_model.json"), "w"), indent=1)
    print("saved %s  %.0fs" % (out, time.time() - t0))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit_cmd(*sys.argv[2:8])
    elif sys.argv[1] == "predict":
        art = pickle.load(open(sys.argv[2], "rb")); pairs = sys.argv[3:]
        for g, t in zip(pairs[::2], pairs[1::2]):
            x = inputs(g, text_of(t), noop=art.get("inputs", ("R8",))[0] != "R8")
            p = predict_ens(art["models"], x)[0] if "models" in art else art["model"].predict_proba(np.c_[x[0], x[-1]])[0, 1]   # old pkl: offset 0
            x = np.r_[x[0], x[-1]]
            print("%s  R8 (as in the model) %.4f  moment %s  P(nonrobust) %.3f  %s" % (os.path.basename(g), x[0], "nan" if np.isnan(x[1]) else "%.3f" % x[1], p,
                                                                     "ALARM" if p >= art["threshold"] else "ok"))
