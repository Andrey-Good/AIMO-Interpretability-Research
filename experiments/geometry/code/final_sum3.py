"""Skywork's final model sum3 (exp 42 (B), sky42.models; checked in exps 43-44): a sum of the standardised scores of models that read
Skywork's own features and were fitted on the other networks' labels -> experiments/geometry/final-models/final_skywork_<tag>.pkl
(aimo_final.Final with a ModelSumCore), its record in final_models.json (skywork, version '<tag> .20') and its rows in
final_predictions.csv. The main Skywork model (L3 .20, final_skywork.pkl) stays as it is; 'pack41.py pack skywork=<tag>' puts this one
into dist/geometry-final-<tag>.zip.
Parts (PARTS or the argument: any subset; tag sum3 for all three, else sum<k>_<short names>, e.g. sum2_qwen_fix):
  deepseek  8 boostings of depth 2 (main_model.fit_main) on [R8 without operators at offset s, final_first_rel], fitted on all
            DeepSeek tasks with org .20 v2 labels (normal scores of DeepSeek's own tasks); score = logit of the mean probability;
  qwen      logistic regression (C = 1) on [A36_msd_lag128, af_final_first_rel, p8_st_hd_k], fitted on all Qwen tasks with org .20 v2
            labels; score = decision function;
  olmo_fix  - z(p32_sp1_n_places_dsur) + 1/2 z(coherence_ex) + 1/2 z(sent_rqa5_far_share_dsur) (the signs of the Olmo model, no fit).
Every part reads Skywork's raw columns as normal scores against Skywork's 209 training tasks (missing = 0; aimo_final.Input, as
final_models41.make_input), is standardised over Skywork's .20-labelled tasks (mean / sd stored), and the parts are added (weight 1).
Then as every final model of exp 41: z over the .20-labelled tasks, 1-D logistic calibration (C = 1) on Skywork's .20 v2 labels,
prior = their share of nonrobust; the answer is False when P(nonrobust) > prior. Skywork's labels are used only here.
Checks: round trip - the object applied to raw table columns equals sky42.models with nothing hidden (after z of both, also per part);
in-sample balanced accuracy of the answer on the .20 labels (and of L3 .20 for comparison).
usage: final_sum3.py [parts, comma-separated; default deepseek,qwen,olmo_fix]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, pickle, time, warnings, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "final-models")
sys.path.insert(0, HERE); sys.path.insert(0, OUT)
import final41 as F
import search37 as Q
import sky42 as S
import main_model as MM
import final_models41 as FM
import aimo_final as A
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
T = "skywork"
PARTS = ["deepseek", "qwen", "olmo_fix"]
SHORT = {"deepseek": "ds", "qwen": "qwen", "olmo_fix": "fix"}
REF = {"deepseek": "DeepSeek model", "qwen": "Qwen model", "olmo_fix": "Olmo fix"}          # the names in sky42.models
COLS = {"deepseek": list(S.DS_COLS), "qwen": list(S.QW_COLS), "olmo_fix": [c for c, _ in S.FIX]}


def tag_of(parts):
    return "sum3" if parts == PARTS else "sum%d_%s" % (len(parts), "_".join(SHORT[p] for p in parts))


def label_count(y):
    return "%d nonrobust / %d robust" % ((y == 1).sum(), (y == 0).sum())


def parts_of(w, parts, inputs, Zs, lab):
    out = []
    for p in parts:
        if p == "deepseek":
            y = w["Y"]["deepseek"]["0.20"]; D = np.flatnonzero(y >= 0); X = S.rows(w, "deepseek", S.DS_COLS)
            ms = [MM.fit_main(np.c_[X[D, s], X[D, 8]], y[D].astype(float), np.ones(len(D))) for s in range(8)]
            out.append(dict(key=p, kind="boost", inputs=COLS[p], models=ms, fitted_on="DeepSeek org .20 v2, " + label_count(y[D])))
        elif p == "qwen":
            y = w["Y"]["qwen"]["0.20"]; D = np.flatnonzero(y >= 0); X = S.rows(w, "qwen", S.QW_COLS)
            m = LogisticRegression(C=1.0, max_iter=2000).fit(X[D], y[D])
            out.append(dict(key=p, kind="lr", inputs=COLS[p], model=m, fitted_on="Qwen org .20 v2, " + label_count(y[D])))
        else:
            out.append(dict(key=p, kind="zsum", inputs=COLS[p], coef=[float(c) for _, c in S.FIX],
                            zmu=[float(Zs[c][lab].mean()) for c in COLS[p]], zsd=[float(Zs[c][lab].std() + 1e-9) for c in COLS[p]],
                            fitted_on="nothing (signs of the Olmo model)"))
        out[-1]["weight"] = 1.0
    return out


def fit(parts):
    assert parts and set(parts) <= set(PARTS), parts
    t0 = time.time(); parts = [p for p in PARTS if p in parts]; tag = tag_of(parts); version = tag + " .20"
    w = F.world(T); ids = list(w["c"]["ids"]); n = len(ids); lab = w["lab"]; y = w["yt"]["0.20"]; tr = np.flatnonzero(y >= 0)
    d, pool = FM.pool_raw(T)
    inputs = {c: FM.make_input(c, d, pool) for p in parts for c in COLS[p]}
    Zs = {c: inp([pool[k] for k in inp.cols]) for c, inp in inputs.items()}
    specs = parts_of(w, parts, inputs, Zs, lab)
    core = A.ModelSumCore(inputs, specs); raw = {c: pool[c] for c in core.raw_columns()}
    v = core.part_values(raw)
    for p in specs:
        p["mu"], p["sd"] = float(v[p["key"]][lab].mean()), float(v[p["key"]][lab].std() + 1e-9)
    s = core.score(raw); zmu, zsd = float(s[lab].mean()), float(s[lab].std() + 1e-9); z = (s - zmu) / zsd

    # round trip against sky42.models (pool matrices, nothing hidden)
    zl = lambda u: (u - u[lab].mean()) / (u[lab].std() + 1e-9)
    R = S.models(w, Q.build_lenses(w), np.zeros(n, bool)); ref = sum(zl(R[REF[p]]) for p in parts)
    if parts == PARTS:
        assert np.allclose(ref, R["sum3"], atol=1e-9)
    rt = float(np.abs(z - zl(ref)).max()); rt_part = {p: float(np.abs(zl(v[p]) - zl(R[REF[p]])).max()) for p in parts}

    cal = LogisticRegression(C=1.0, max_iter=1000).fit(z[tr, None], y[tr]); prior = float((y[tr] == 1).mean())
    fin = A.Final(T, FM.MODEL_ID[T], version, core, zmu, zsd, (float(cal.intercept_[0]), float(cal.coef_[0, 0])), prior,
                  dict(labels=labels_of(parts), exp="41 (model of exp 42)", trained=time.strftime("%Y-%m-%d %H:%M")))
    assert np.allclose(fin.z(raw), z)
    p_ = fin.proba(raw); ans = np.array(fin.is_robust(raw)); thr_z = (np.log(prior / (1 - prior)) - fin.calib[0]) / fin.calib[1]
    ba = balanced(ans, y, tr)
    old = pickle.load(open(os.path.join(OUT, "final_skywork.pkl"), "rb"))["model"]; old_raw = {c: pool[c] for c in old.raw_columns()}
    ba_old = balanced(np.array(old.is_robust(old_raw)), y, tr)
    rec = dict(version=version, labels=labels_of(parts), raw_columns=fin.raw_columns(), calibration=list(fin.calib), prior=prior,
               z=[zmu, zsd], threshold_z=float(thr_z), round_trip_max_diff=rt, round_trip_parts=rt_part, n_train_20=int(len(tr)),
               n_nonrobust_20=int((y[tr] == 1).sum()), flagged_share_all_tasks=float((~ans).mean()),
               flagged_nonrobust_20=int((~ans[tr] & (y[tr] == 1)).sum()), flagged_robust_20=int((~ans[tr] & (y[tr] == 0)).sum()),
               balanced_accuracy_in_sample_20=ba, balanced_accuracy_in_sample_20_L3=ba_old,
               parts=[record_of(p) for p in specs])
    pickle.dump(dict(model=fin, record=rec), open(os.path.join(OUT, "final_%s_%s.pkl" % (T, tag)), "wb"))
    save_record(version, rec)
    save_predictions(version, ids, y, p_, ans)
    print("%s %s: %d raw columns | round trip %.1e (parts %s) | calib %s prior %.3f (z > %.2f) | flagged %.0f%% of all tasks, "
          "%d / %d nonrobust, %d / %d robust (.20) | BA in sample %.3f (L3 .20: %.3f) | %.0fs" % (
              T, version, len(rec["raw_columns"]), rt, {k: "%.1e" % x for k, x in rt_part.items()}, np.round(fin.calib, 3), prior,
              thr_z, 100 * rec["flagged_share_all_tasks"], rec["flagged_nonrobust_20"], rec["n_nonrobust_20"], rec["flagged_robust_20"],
              rec["n_train_20"] - rec["n_nonrobust_20"], ba, ba_old, time.time() - t0), flush=True)
    return fin, rec


def balanced(ans, y, tr):
    """balanced accuracy of the answer (False = nonrobust) on the labelled tasks tr"""
    a, t = ~ans[tr], y[tr]
    return float(0.5 * ((a & (t == 1)).sum() / (t == 1).sum() + (~a & (t == 0)).sum() / (t == 0).sum()))


def labels_of(parts):
    what = {"deepseek": "DeepSeek model (DeepSeek org .20 v2)", "qwen": "Qwen model (Qwen org .20 v2)", "olmo_fix": "Olmo fix (no fit)"}
    return " + ".join(what[p] for p in parts) + " on Skywork's features; calibration on Skywork org .20 v2"


def record_of(p):
    r = dict(key=p["key"], kind=p["kind"], inputs=p["inputs"], weight=p["weight"], mu=p["mu"], sd=p["sd"], fitted_on=p["fitted_on"])
    if p["kind"] == "lr":
        r.update(coef=p["model"].coef_[0].tolist(), intercept=float(p["model"].intercept_[0]))
    elif p["kind"] == "zsum":
        r.update(coef=p["coef"], zmu=p["zmu"], zsd=p["zsd"])
    else:
        r.update(n_models=len(p["models"]), params=MM.PARAMS)
    return r


def save_record(version, rec):
    f = os.path.join(OUT, "final_models.json"); s = json.load(open(f, encoding="utf-8")); s[T][version] = rec
    json.dump(s, open(f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def save_predictions(version, ids, y, p, ans):
    """the rows of this version in final_predictions.csv (replaced if present; the other rows untouched)"""
    f = os.path.join(OUT, "final_predictions.csv"); rows = list(csv.reader(open(f, encoding="utf-8", newline="")))
    body = [r for r in rows[1:] if not (r[0] == T and r[1] == version)]
    body += [[T, version, tid, {1: "nonrobust", 0: "robust", -1: "excluded"}[int(y[i])], round(float(p[i]), 4), bool(ans[i])]
             for i, tid in enumerate(ids)]
    with open(f, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([rows[0]] + body)


if __name__ == "__main__":
    fit(sys.argv[1].split(",") if len(sys.argv) > 1 else PARTS)
