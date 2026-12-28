"""Final model for Olmo-3-7B-Think (Andrey's decision 30.10, after exp 32): a sum of standardised parts, trained on the
organizer-style labels .20 of all 132 labelled Olmo tasks (12 nonrobust, 120 robust; the 77 excluded tasks are not training
examples, but they are part of the reference for the normal scores and get predictions).
  T   - the trio: lens O top 3 of all 132 tasks, (- share_op_powsub + U p32_rqa5_TT - U p8_sp1_mom_tr_per1k_dsur) / sqrt 3;
  P   - new places: - p32_sp1_n_places_dsur;
  coh - + coherence_ex, far - + sent_rqa5_far_share_dsur (weight 1/2 each);
  L   - the other models' logistic regression: lens X top 50 of the DeepSeek / Qwen / Skywork labels .20, fitted on their labelled
        rows (C = 0.1, balanced), applied to Olmo's inputs.
  version 'L'   (main):   z(T) + z(P) + z(L) + 1/2 z(coh) + 1/2 z(far)   (exp 32 part 6 'F5PL sum')
  version 'noL' (second): z(T) + z(P) + 1/2 z(coh) + 1/2 z(far)          ('F5P sum')
Inputs are normal scores against the 209 training tasks as in exp 32 (rank -> normal quantile, missing = 0; U-shapes from
|quantile - 0.5|; groups = mean of the members' signed normal scores); z = standardised over the 132 labelled tasks.
P(nonrobust): a 1-D logistic calibration fitted on the leave-one-out scores (every step without the task and its copies, the
trio and L rebuilt), so it is not tuned on scores of tasks the model has seen. Alarm threshold: the share of nonrobust tasks.
usage: olmo_model.py fit <out_dir> [n_jobs]
       olmo_model.py predict <model.pkl> <olmo_tab_dir> <text32_olmo.csv> [<out.csv>]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, pickle, sys, time, warnings, numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EXP32 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "32-olmo-holdout")          # text32_<model>.csv of exp 32
FIXED = (("P", "p32_sp1_n_places_dsur"), ("coh", "coherence_ex"), ("far", "sent_rqa5_far_share_dsur"))
WEIGHT = {"T": 1.0, "P": 1.0, "L": 1.0, "coh": 0.5, "far": 0.5}
VERSIONS = {"L": ("T", "P", "L", "coh", "far"), "noL": ("T", "P", "coh", "far")}


def midq(ref, x):
    """quantile of x among the sorted reference values (mid-rank, as rankdata / (n + 1) on the training tasks); nan stays nan"""
    x = np.asarray(x, float); lo = np.searchsorted(ref, x, "left"); hi = np.searchsorted(ref, x, "right")
    return np.where(np.isfinite(x), (lo + (hi - lo + 1) / 2.0) / (len(ref) + 1), np.nan)


def nsc(ref, x):
    return norm.ppf(midq(ref, x))


class Input:
    """one candidate of exp 32 as a function of raw columns: R single, E U-shape, C group mean, T problem / answer text"""
    def __init__(self, name, kind, cols, signs, raw):
        self.name, self.kind, self.cols, self.signs = name, kind, list(cols), np.asarray(signs, float)
        fin = lambda v: np.sort(v[np.isfinite(v)])
        self.ref = [fin(np.asarray(r, float)) for r in raw]
        if kind == "E":
            self.refE = fin(np.abs(midq(self.ref[0], raw[0]) - 0.5))
        if kind == "C":
            self.refC = fin(self._cmean(raw))

    def _cmean(self, raw):
        Z = np.vstack([nsc(r, v) for r, v in zip(self.ref, raw)]) * self.signs[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean(Z, 0)

    def __call__(self, raw):
        if self.kind == "E":
            z = nsc(self.refE, np.abs(midq(self.ref[0], raw[0]) - 0.5))
        elif self.kind == "C":
            z = nsc(self.refC, self._cmean(raw))
        else:
            z = nsc(self.ref[0], raw[0])
        return np.nan_to_num(z)


class OlmoModel:
    """raw columns of new tasks -> the parts -> standardised sum -> calibrated P(nonrobust)"""
    def __init__(self, version, inputs, trio, fixed, L, std, calib):
        self.version, self.inputs, self.trio, self.fixed, self.L, self.std, self.calib = version, inputs, trio, fixed, L, std, calib

    def raw_columns(self):
        return sorted({c for nm in self._used() for c in self.inputs[nm].cols})

    def _used(self):
        u = [nm for nm, _ in self.trio] + [nm for _, nm, _ in self.fixed]
        return u + (list(self.L["names"]) if "L" in VERSIONS[self.version] else [])

    def parts(self, raw):
        n = len(next(iter(raw.values())))
        Z = {nm: self.inputs[nm]([raw.get(c, np.full(n, np.nan)) for c in self.inputs[nm].cols]) for nm in set(self._used())}
        out = {"T": sum(s * Z[nm] for nm, s in self.trio) / np.sqrt(len(self.trio))}
        for key, nm, s in self.fixed:
            out[key] = s * Z[nm]
        if "L" in VERSIONS[self.version]:
            out["L"] = sum(w * Z[nm] for nm, w in zip(self.L["names"], self.L["w"])) + self.L["b"]
        return out

    def score(self, raw):
        P = self.parts(raw)
        return sum(WEIGHT[k] * (P[k] - self.std[k][0]) / self.std[k][1] for k in VERSIONS[self.version])

    def predict(self, raw):
        a, b = self.calib
        return 1 / (1 + np.exp(-(a + b * self.score(raw))))


def load_raw(tab, text_csv, cols):
    """raw values of the needed columns for every task of the tables (the parser of exp 19-32)"""
    import screen19 as S19
    ids, _, _, data = S19.load_tables(tab)
    T = {r["task_id"]: r for r in csv.DictReader(open(text_csv, encoding="utf-8"))}; raw = {}
    for c in cols:
        if c.startswith("T: "):
            raw[c] = np.array([float(T[i][c[3:]]) if i in T and T[i][c[3:]] not in ("", "nan") else np.nan for i in ids])
        elif c in data:
            raw[c] = data[c]
    return ids, raw, [c for c in cols if c not in raw]


def calib_fit(s, yv):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=100.0, max_iter=1000).fit(s[:, None], yv)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def loo_one(c, t):
    """the two version scores of task t from a model built without t and its copies (own32 'F5PL sum' / 'F5P sum')"""
    import loo32 as L, olmo32 as P, own32 as W
    Mo, y, src, lab = c["Mo"], c["y"], c["src"], c["lab"]; hidden = c["dup"] == c["dup"][t]; xp = W.x_part(c, hidden)
    D = np.flatnonzero((y >= 0) & ~hidden); zO = L.z_auc(Mo, D, y[D], src[D]); s = np.where(zO >= 0, 1.0, -1.0)
    tri = P.top_list(np.abs(zO), c["have"], c["cgrp"], 3); zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    part = {"T": zl((Mo[tri] * s[tri][:, None]).sum(0) / np.sqrt(3)), "L": zl(xp["Lsc"])}
    for k, nm in FIXED:
        part[k] = zl(Mo[c["fix"][k]] * xp["sgn"][k])
    return {v: float(sum(WEIGHT[k] * part[k][t] for k in ks)) for v, ks in VERSIONS.items()}, tuple(sorted(c["names"][i] for i in tri))


def fit_cmd(out, n_jobs=8):
    import loo32 as L, olmo32 as P, own32 as W
    from olmo_model import OlmoModel, Input                       # pickled as olmo_model.*, not __main__.*
    from joblib import Parallel, delayed
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    d, Mo, have, oth, names, cgrp = L.setup(EXP32); y, src, dup, ids = d["y"], d["src"], d["dup"], d["ids"]; lab = np.flatnonzero(y >= 0)
    c = dict(Mo=Mo, have=have, oth=oth, names=names, cgrp=cgrp, y=y, src=src, dup=dup, lab=lab, ids=ids, fix={k: names.index(v) for k, v in FIXED})
    keys, Traw = L.text_rows(EXP32, ids, "olmo"); ncol = len(d["names"])
    # the parts, fitted on all labelled tasks
    zO = L.z_auc(Mo, lab, y[lab], src[lab]); tri = P.top_list(np.abs(zO), have, cgrp, 3)
    trio = [(names[i], 1.0 if zO[i] >= 0 else -1.0) for i in tri]
    xp = W.x_part(c, np.zeros(len(y), bool)); fixed = [(k, nm, xp["sgn"][k]) for k, nm in FIXED]
    Lp = dict(names=[names[i] for i in xp["top"]], w=xp["w0"].tolist(), b=xp["b0"])
    inputs = {}
    for nm in set([n for n, _ in trio] + [nm for _, nm, _ in fixed] + Lp["names"]):
        i = names.index(nm)
        if i >= ncol:
            inputs[nm] = Input(nm, "T", [nm], [1.0], [Traw[keys.index(nm[3:])]])
        elif d["kind"][i] == "C":
            g, ctr, mem, sg = d["groups"][i - len(d["cols"])]; inputs[nm] = Input(nm, "C", [d["cols"][m] for m in mem], sg, d["Rraw"][mem])
        else:
            b = d["base"][i]; inputs[nm] = Input(nm, d["kind"][i], [d["cols"][b]], [1.0], [d["Rraw"][b]])
    rt = max(float(np.abs(inputs[nm]([d["Rraw"][d["cols"].index(cc)] if not cc.startswith("T: ") else Traw[keys.index(cc[3:])] for cc in inputs[nm].cols]) - Mo[names.index(nm)]).max()) for nm in inputs)
    print("fit %.0fs: trio %s; %d inputs, round trip of the normal scores max |diff| %.1e" % (time.time() - t0, trio, len(inputs), rt), flush=True)
    raw_all = {}
    for nm in inputs:
        for cc in inputs[nm].cols:
            raw_all[cc] = Traw[keys.index(cc[3:])] if cc.startswith("T: ") else d["Rraw"][d["cols"].index(cc)]
    base = OlmoModel("L", inputs, trio, fixed, Lp, None, None); prt = base.parts(raw_all)
    std = {k: (float(v[lab].mean()), float(v[lab].std())) for k, v in prt.items()}
    # leave-one-out scores -> calibration and honest numbers
    LO = Parallel(n_jobs=n_jobs)(delayed(loo_one)(c, t) for t in lab)
    same = sum(tr == tuple(sorted(n for n, _ in trio)) for _, tr in LO)
    S = {v: np.array([r[0][v] for r in LO]) for v in VERSIONS}; lm = W.loo_metrics(c, S, y); yl = y[lab]
    res = dict(labels="organizer-style Olmo, threshold 0.20", n_train=int(len(lab)), n_nonrobust=int((yl == 1).sum()),
               trio=trio, fixed=[(k, nm, s) for k, nm, s in fixed], trio_same_in_loo_folds=int(same),
               L_inputs=sorted(zip(Lp["names"], np.round(Lp["w"], 3).tolist()), key=lambda r: -abs(r[1])), L_intercept=round(Lp["b"], 3),
               std={k: [round(a, 4), round(b, 4)] for k, (a, b) in std.items()}, versions={})
    thr = float((yl == 1).mean()); models = {}; p_loo = {}
    for v in VERSIONS:
        a, b = calib_fit(S[v], yl)
        pl = np.zeros(len(lab))                                 # honest probabilities: calibration without the task itself
        for i in range(len(lab)):
            k = np.ones(len(lab), bool); k[i] = False; aa, bb = calib_fit(S[v][k], yl[k]); pl[i] = 1 / (1 + np.exp(-(aa + bb * S[v][i])))
        p_loo[v] = pl
        m = OlmoModel(v, inputs, trio, fixed, Lp, std, (a, b)); models[v] = m
        al = pl >= thr
        res["versions"][v] = dict(parts=list(VERSIONS[v]), calibration=[round(a, 4), round(b, 4)], threshold=round(thr, 4),
                                  loo=dict(auc=round(lm[v][0], 3), ll_gain_pct=round(lm[v][1], 1), fp_at_9_of_12=lm[v][2], fp_at_10_of_12=lm[v][3],
                                           at_threshold=dict(caught=int((al & (yl == 1)).sum()), false_alarms=int((al & (yl == 0)).sum()))))
        pickle.dump(dict(model=m, version=v, inputs=m.raw_columns(), labels=res["labels"], n_train=res["n_train"], n_nonrobust=res["n_nonrobust"],
                         threshold=thr, trained=time.strftime("%Y-%m-%d %H:%M"), loo=res["versions"][v]["loo"]),
                    open(os.path.join(out, "olmo_model.pkl" if v == "L" else "olmo_model_noL.pkl"), "wb"))
        print("version %s: %s" % (v, res["versions"][v]), flush=True)
    # predictions; the round trip through the table parser
    pf = {v: models[v].predict(raw_all) for v in VERSIONS}
    ids2, raw2, miss = load_raw(P.TAB, os.path.join(EXP32, "text32_olmo.csv"), models["L"].raw_columns())
    assert ids2 == ids and not miss, miss
    res["round_trip_max_diff"] = max(float(np.abs(models[v].predict(raw2) - pf[v]).max()) for v in VERSIONS)
    nm_ = {1: "nonrobust", 0: "robust", -1: "excluded"}; pos = {t: i for i, t in enumerate(lab)}
    with open(os.path.join(out, "olmo_predictions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["task_id", "label_org020", "T", "P", "L", "coh", "far", "p_loo_L", "p_loo_noL", "p_fit_L", "p_fit_noL"])
        for i, t in enumerate(ids):
            j = pos.get(i)
            w.writerow([t, nm_[int(y[i])]] + [round(float((prt[k][i] - std[k][0]) / std[k][1]), 3) for k in ("T", "P", "L", "coh", "far")]
                       + ["" if j is None else round(float(p_loo[v][j]), 4) for v in VERSIONS] + [round(float(pf[v][i]), 4) for v in VERSIONS])
    res["in_sample_auc"] = {v: round(float(P.auc_src(pf[v][None], lab, yl, src[lab])[0]), 3) for v in VERSIONS}
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "olmo_model.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("trio the same in %d of %d LOO folds; in-sample AUC %s; round trip %.1e; saved %s %.0fs" % (
        same, len(lab), res["in_sample_auc"], res["round_trip_max_diff"], out, time.time() - t0), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit_cmd(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif sys.argv[1] == "predict":
        art = pickle.load(open(sys.argv[2], "rb"))
        ids, raw, miss = load_raw(sys.argv[3], sys.argv[4], art["inputs"])
        if miss:
            print("missing columns (taken as the median): %s" % miss, flush=True)
        p = art["model"].predict(raw); rows = [(t, float(q), "ALARM" if q >= art["threshold"] else "ok") for t, q in zip(ids, p)]
        if len(sys.argv) > 5:
            with open(sys.argv[5], "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh); w.writerow(["task_id", "p_nonrobust", "alarm"]); w.writerows([(t, round(q, 4), a) for t, q, a in rows])
        for t, q, a in rows:
            print("%s  P(nonrobust) %.3f  %s" % (t, q, a))
