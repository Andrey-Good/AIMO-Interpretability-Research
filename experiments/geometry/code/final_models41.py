"""Exp 41: the final models fitted on all labelled tasks (choices of exp 41) -> experiments/geometry/final-models/.
  final_<net>.pkl      the main version; final_<net>_alt.pkl the alternative (aimo_final.Final; dict with the model and its record)
  final_models.json    per version: training labels, raw input columns, parts with their inputs and weights, calibration, prior
  final_predictions.csv  every network x task: .20 v2 label, P(nonrobust) and the answer of both versions (in-sample)
Versions (main / alternative):
  deepseek  main_model on ours v2 (exp 36)                 / on ours (exp 01, the model sent until now)
  qwen      qwen_model on org .20                          / on org .10
  olmo      z(P) + 1/2 z(coh) + 1/2 z(far) + z(L .10)      / + z(T .10) (the structure of exps 32-40 trained on .10)
  skywork   L3 on .20                                      / L3 on .10
Every version: the score of fold41 on all tasks (nothing hidden), z over the .20-labelled tasks, a 1-D logistic calibration (C = 1)
on their .20 v2 labels, prior = their share of nonrobust; answer False when P(nonrobust) > prior.
Checks: the Final objects rebuilt from raw table columns give the fold41 scores (round trip), and the qwen copy equals qwen_model.
usage: final_models41.py [out_dir]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, pickle, time, warnings, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "final-models")
sys.path.insert(0, HERE); sys.path.insert(0, OUT)
import final41 as F
import search37 as Q
import loo32 as L
import olmo32 as P
import olmo31 as O31
import main_model as MM
import qwen_model as QM
import aimo_final as A
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
MODEL_ID = {"deepseek": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "qwen": "Qwen/Qwen3.5-4B", "olmo": "allenai/Olmo-3-7B-Think",
            "skywork": "Skywork/Skywork-OR1-Math-7B"}
CHOICE = {"deepseek": ("DeepSeek ours v2", "DeepSeek ours"), "qwen": ("Qwen .20", "Qwen .10"), "olmo": ("fix + L.10", "final T.10 L.10"),
          "skywork": ("L3 .20", "L3 .10")}
LABELS = {"DeepSeek ours v2": "our soft labels v2 (1 - robust_score, weight 1 - p_band; labels/02 ours)",
          "DeepSeek ours": "our soft labels of exp 01 (the model sent until now)", "Qwen .20": "org .20 v2", "Qwen .10": "org .10 v2",
          "fix + L.10": "fixed parts (signs: lens of the other three at .10); L on the other three networks' org .10 v2",
          "final T.10 L.10": "trio on Olmo's org .10 v2; L on the other three networks' org .10 v2",
          "L3 .20": "L on the other three networks' org .20 v2", "L3 .10": "L on the other three networks' org .10 v2"}
R8C = ["R8_noop_off%d" % s for s in range(MM.OFFSETS)]


def pool_raw(net):
    """raw columns of the pool of exps 32-40 for one network: {column: values over the 209 tasks} and the pool layout"""
    d = P.prepare(); keys, Traw = L.text_rows(Q.X.OUT32, d["ids"], net)
    R = d["Rraw"] if net == "olmo" else O31.other_models(d["ids"], d["cols"])[net][0]
    raw = {c: R[j] for j, c in enumerate(d["cols"])}; raw.update({"T: " + k: Traw[j] for j, k in enumerate(keys)})
    return d, raw


def make_input(nm, d, raw):
    ncol = len(d["names"])
    if nm.startswith("T: "):
        return A.Input(nm, "T", [nm], [1.0], [raw[nm]])
    i = d["names"].index(nm); assert i < ncol
    if d["kind"][i] == "C":
        g, ctr, mem, sg = d["groups"][i - len(d["cols"])]; cols = [d["cols"][m] for m in mem]
        return A.Input(nm, "C", cols, sg, [raw[c] for c in cols])
    c = d["cols"][d["base"][i]]
    return A.Input(nm, d["kind"][i], [c], [1.0], [raw[c]])


def part(key, weight, terms, b, v, lab):
    return dict(key=key, weight=float(weight), terms=[(n, float(c)) for n, c in terms], b=float(b), mu=float(v[lab].mean()),
                sd=float(v[lab].std() + 1e-9))


def sum_core(w, info, version):
    t = w["target"]; names = w["c"]["names"]; Mt = w["W"][t][0].astype(np.float64); lab = w["lab"]; parts = []
    Lk = {"fix + L.10": "L.10", "final T.10 L.10": "L.10", "L3 .20": "L3 .20", "L3 .10": "L3 .10"}[version]
    li = info[Lk]; terms = [(names[i], c) for i, c in zip(li["top"], li["coef"])]
    Lv = li["intercept"] + sum(c * Mt[i] for i, c in zip(li["top"], li["coef"]))
    if t == "olmo":
        sg = info["fix.10"]
        for key, wt in (("P", 1.0), ("coh", 0.5), ("far", 0.5)):
            f = w["c"]["fix"][key]; parts.append(part(key, wt, [(names[f], sg[key])], 0.0, Mt[f] * sg[key], lab))
        if version.startswith("final"):
            ti = info["T.10"]; tt = [(names[i], s / np.sqrt(3)) for i, s in zip(ti["tri"], ti["sign"])]
            parts.append(part("T", 1.0, tt, 0.0, sum(c * Mt[i] for i, (_, c) in zip(ti["tri"], tt)), lab))
    parts.append(part("L", 1.0, terms, li["intercept"], Lv, lab))
    d, raw = pool_raw(t); inputs = {nm: make_input(nm, d, raw) for p in parts for nm, _ in p["terms"]}
    core = A.SumCore(inputs, parts)
    return core, {c: raw[c] for c in core.raw_columns()}


def fit_all(out):
    t0 = time.time(); summary, rows = {}, []
    for t in F.NETS:
        w = F.world(t); LZ = Q.build_lenses(w); n = len(w["c"]["ids"]); hid = np.zeros(n, bool)
        sc, info = F.fold41(w, LZ, hid); y = w["yt"]["0.20"]; lab = w["lab"]; tr = np.flatnonzero(y >= 0); summary[t] = {}
        for k, version in enumerate(CHOICE[t]):
            if t == "deepseek":
                X8 = w["X8"]; nm = version.split(" ", 1)[1]; sv, wv = w["ours"] if nm == "ours" else w["ours2"]
                Dv = np.flatnonzero(wv > 0); ms = [MM.fit_main(np.c_[X8[Dv, s], X8[Dv, MM.OFFSETS]], sv[Dv], wv[Dv]) for s in range(MM.OFFSETS)]
                core = A.BoostCore(ms, R8C, "moment"); raw = {c: X8[:, j] for j, c in enumerate(R8C + ["moment"])}
            elif t == "qwen":
                thr = "0" + version.split()[1]; yv = w["yt"][thr]; Dv = np.flatnonzero(yv >= 0)
                core = A.LRCore(QM.INPUTS).fit(w["X3"][Dv], yv[Dv].astype(float)); raw = {c: w["X3"][:, j] for j, c in enumerate(QM.INPUTS)}
                ref = X_logit(QM.Model().fit(w["X3"][Dv], yv[Dv].astype(float)).predict(w["X3"]))
                assert np.abs(core.score(raw) - ref).max() < 1e-9
            else:
                core, raw = sum_core(w, info, version)
            s = core.score(raw); zmu, zsd = float(s[lab].mean()), float(s[lab].std() + 1e-9); z = (s - zmu) / zsd
            r = sc[version]; rt = float(np.abs(z - (r - r[lab].mean()) / (r[lab].std() + 1e-9)).max())   # fold41 L3 is unstandardised
            cal = LogisticRegression(C=1.0, max_iter=1000).fit(z[tr, None], y[tr]); prior = float((y[tr] == 1).mean())
            fin = A.Final(t, MODEL_ID[t], version, core, zmu, zsd, (float(cal.intercept_[0]), float(cal.coef_[0, 0])), prior,
                          dict(labels=LABELS[version], exp="41", trained=time.strftime("%Y-%m-%d %H:%M")))
            p = fin.proba(raw); ans = np.array(fin.is_robust(raw))
            assert np.allclose(fin.z(raw), z)
            rec = dict(version=version, labels=LABELS[version], raw_columns=fin.raw_columns(), calibration=list(fin.calib), prior=prior,
                       z=[zmu, zsd], round_trip_max_diff=rt, n_train_20=int(len(tr)), n_nonrobust_20=int((y[tr] == 1).sum()),
                       flagged_share_all_tasks=float((~ans).mean()), flagged_nonrobust_20=int((~ans[tr] & (y[tr] == 1)).sum()),
                       flagged_robust_20=int((~ans[tr] & (y[tr] == 0)).sum()))
            if isinstance(core, A.SumCore):
                rec["parts"] = [dict(key=p_["key"], weight=p_["weight"], intercept=p_["b"], mu=p_["mu"], sd=p_["sd"],
                                     terms=sorted(p_["terms"], key=lambda r: -abs(r[1]))) for p_ in core.parts]
            summary[t][version] = rec
            pickle.dump(dict(model=fin, record=rec), open(os.path.join(out, "final_%s%s.pkl" % (t, "" if k == 0 else "_alt")), "wb"))
            for i, tid in enumerate(w["c"]["ids"]):
                rows.append([t, version, tid, {1: "nonrobust", 0: "robust", -1: "excluded"}[int(y[i])], round(float(p[i]), 4), bool(ans[i])])
            print("%-8s %-18s round trip %.1e | calib %s prior %.3f | flagged %.0f%% of all tasks, %d / %d nonrobust, %d / %d robust (.20)" % (
                t, version, rt, np.round(fin.calib, 3), prior, 100 * rec["flagged_share_all_tasks"], rec["flagged_nonrobust_20"],
                rec["n_nonrobust_20"], rec["flagged_robust_20"], rec["n_train_20"] - rec["n_nonrobust_20"]), flush=True)
    json.dump(summary, open(os.path.join(out, "final_models.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    with open(os.path.join(out, "final_predictions.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["network", "version", "task_id", "label_020_v2", "p_nonrobust_in_sample", "answer_is_robust"]); wr.writerows(rows)
    print("saved %s %.0fs" % (out, time.time() - t0))


def X_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


if __name__ == "__main__":
    fit_all(sys.argv[1] if len(sys.argv) > 1 else OUT)
