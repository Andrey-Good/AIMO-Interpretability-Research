"""Exp 54 shared helpers: current (v2) labels of DeepSeek, cached features, small metrics. CPU only.
Label sets: ours (soft; 12 nonrobust / 16 band / 181 robust), org O_0.10 / 0.20 / 0.30 (hard, excluded weight 0), and the v1 versions for comparison."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("JOBS", "10")
import csv, json, sys, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CODE = os.path.join(REPO, "experiments", "geometry", "code")
sys.path.insert(0, CODE)
import harness12 as H
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

LAB1 = os.path.join(REPO, "experiments", "labels", "01-multi-model-20261028")
LAB2 = os.path.join(REPO, "experiments", "labels", "02-regraded-20261031")
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


def ours_set(path, B):
    L = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[L[t]["hard_label"]] for t in B["ids"]])
    types = ("typos", "rename", "rephrase", "distract", "domain")
    return dict(soft=np.array([1 - float(L[t]["robust_score"]) for t in B["ids"]]), W=np.array([1 - float(L[t]["p_band"]) for t in B["ids"]]),
                hard=hard, strat=np.where(hard == -1, 2, hard), base_acc=np.array([float(L[t]["base_acc"]) for t in B["ids"]]),
                acc=np.array([[float(L[t]["acc_" + k]) for k in types] for t in B["ids"]]),
                zone_conf=np.array([float(L[t]["zone_confidence"]) for t in B["ids"]]), max_drop=np.array([float(L[t]["max_drop"]) for t in B["ids"]]))


def org_set(path, thr, B):
    O = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    y = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[t]["org_hard_" + thr]] for t in B["ids"]])
    return dict(soft=(y == 1).astype(float), W=(y >= 0).astype(float), hard=y, strat=np.where(y == -1, 2, y))


def label_sets(B0, version=2):
    d = LAB2 if version == 2 else LAB1
    S = {"ours": ours_set(os.path.join(d, "ours", "labels-deepseek.csv"), B0)}
    for thr in ("0.10", "0.20", "0.30"):
        S["O_" + thr] = org_set(os.path.join(d, "org-style", "org-deepseek.csv"), thr, B0)
    return S


def auc(y, x):
    y = np.asarray(y); x = np.asarray(x, float); ok = ~np.isnan(x)
    return float(roc_auc_score(y[ok], x[ok])) if len(set(y[ok])) == 2 and ok.sum() > 4 else float("nan")


def ll_of(p, L):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float((-(L["W"] * (L["soft"] * np.log(p) + (1 - L["soft"]) * np.log(1 - p)))).sum() / L["W"].sum())


def task_loss(p, L):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -L["W"] * (L["soft"] * np.log(p) + (1 - L["soft"]) * np.log(1 - p))


def alarms70(p, L, zone=None):
    """false alarms (robust above threshold) when ceil(0.7 * nonrobust) nonrobust are caught; AUC, AUC in the zone R8 > 2.19"""
    h = L["hard"]; pos, neg = h == 1, h == 0; m = pos | neg
    k = int(np.ceil(0.7 * pos.sum())); pk = np.sort(p[pos])[::-1][k - 1]
    r = dict(auc=round(auc(pos[m], p[m]), 3), k=k, n_pos=int(pos.sum()), caught=int((p[pos] >= pk).sum()), FP=int((p[neg] >= pk).sum()), n_neg=int(neg.sum()))
    if zone is not None:
        z = zone & m; r["auc_zone"] = round(auc(pos[z], p[z]), 3)
    return r


def boot_dll(pa, pb, L, n=2000, seed=0):
    d = task_loss(pa, L) - task_loss(pb, L); idx = np.flatnonzero(L["W"] > 0)
    bt = np.random.default_rng(seed).choice(idx, (n, len(idx)))
    bs = d[bt].sum(1) / L["W"][bt].sum(1)
    return [round(float(d.sum() / L["W"].sum()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def setup():
    """returns B0 (base arrays of the 209 tasks, original v1 labels inside), sets v2, sets v1, R12 (f12b), plus zone"""
    B0 = dict(H.base())
    S2 = label_sets(B0, 2); S1 = label_sets(B0, 1)
    R12 = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B0)
    return B0, S2, S1, R12


def use(B0, L):
    """make harness12 train/evaluate on label set L"""
    H._CACHE["B"] = dict(B0, **{k: L[k] for k in ("soft", "W", "hard", "strat")})
    H._CACHE["B"]["thr"] = float(np.average(L["soft"], weights=L["W"]))
