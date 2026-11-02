"""Codabench Small Model Track entry for the final models of exp 41 (experiments/geometry/final-models, 41-final-models).

For each model_id: the artifact artifacts/final_<net>.pkl (aimo_final.Final). server_features.extract generates the reasoning on the
GPU as in the training traces, takes the last layer and computes the raw feature columns the model needs (featpipe.py: the feature
scripts of the training tables in featcode/, the training corpus references in corpus/<net>/); Final.is_robust answers False (nonrobust) when the calibrated P(nonrobust) > the training share of
.20 nonrobust (the balanced decision of exp 41: the test is about half nonrobust, val-sample 19 of 28).
A reasoning that does not reach EOS in its time is cut to the longest prefix length K with a prefix model (exp 46):
artifacts/prefix/final_<net>_k<K>.pkl with its corpus references corpus/<net>/k<K>/ (none packed -> such a problem is answered False).
Swapping a model = replacing artifacts/final_<net>.pkl by another pickle of experiments/geometry/final-models (e.g. final_<net>_alt.pkl),
as long as server_features computes its raw_columns().
A problem without features (no EOS and no prefix model, no time, an error) is answered False.
Optional threshold.json {"scale": s} next to this file: answer False when P(nonrobust) > s * prior (s = 1 without the file; the
leaderboard threshold variants of 01.11: s = 0.5 flags more problems as nonrobust, s = 2 and 3 fewer).

Time (v3, 01.11): the server runs every case alone in a fresh process (Small Track log of 01.11: 14 cases, 3600 s for the run), so the
run's clock lives in a file of the temp directory named after the parent process (the ingestion): its first case writes the start,
every case counts itself. A case gets the time left divided by the cases expected to be left (budget.json: total_s, cases; after the
expected number, a quarter of the time left); with less than MIN_CASE seconds it answers at once, so that no case is skipped.
v9 (threshold.json {"combine": true, "online": true, "tm_k": 2048}): the teammate's perturbation score (twirlz-17, aimo-whitebox: tm/,
artifacts/tm_head.json) is computed by server_features.extract right after our generation, on the same loaded model, on the first 2048
generated tokens of OUR sampled reasoning (tm2048.py = exp 47 p47_tm_k2048), standardized per network (artifacts/tm2048_norm.json: mean and
sd over the training tasks) to tm_z (higher = more robust). Our part: the prefix model at K = 8192 (generation stops there), u = sign(b) z
(higher = nonrobust). c = .5 (-tm_z) + .5 u; the answer is robust when c <= ref, the online reference = the median c of this network's
earlier cases of the run (decide, _online_cut; the run's first case: 0 = the training median of c). tm missing -> u <= the online u reference;
our features missing -> tm_z >= 0."""
import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import time

T_IMPORT = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aimo_final  # noqa: F401  the pickles refer to aimo_final.*
import server_features

NETS = {"deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "deepseek", "Qwen/Qwen3.5-4B": "qwen", "allenai/Olmo-3-7B-Think": "olmo",
        "Skywork/Skywork-OR1-Math-7B": "skywork"}
BUDGET = {"total_s": 3700.0, "cases": 14}           # the server's job limit is 4200 s with a 180 s margin (log of 01.11; the FAQ says 3600)
if os.path.exists(os.path.join(HERE, "budget.json")):
    BUDGET.update(json.load(open(os.path.join(HERE, "budget.json"))))
# seconds per case by network (v9): the whole time of a case = import/overhead (~10 s, outside) + model load + generation to K = 8192 tokens
# (or EOS) + the teammate's score on 2048 tokens (TM_S of server_features, ~10 forward passes of ~2.3k tokens) + the teacher-forced pass and features.
# Server speeds qwen ~67, skywork ~74, olmo ~47, deepseek ~61 tok/s: 122 / 111 / 174 / 134 s of generation, plus ~60 s of load, pass and features
# and 20 s for the score: 202 / 191 / 254 / 214 s. Shares (every share used) for the public mix (qwen 5, skywork 3, olmo 3, deepseek 3):
# 5 x 235 + 3 x 215 + 3 x 270 + 3 x 230 = 3320 s + 14 x 10 = 3460 s <= 3800 s (the 4200 s job limit; total_s 3700 + the margin)
SHARE = {"qwen": 235.0, "skywork": 215.0, "deepseek": 230.0, "olmo": 270.0}
MIN_CASE = 75.0                                     # less than this left for a case -> answer without the model
# v3 on the server: ppid 1 and a fresh temp directory per case (every case counted itself first: a fixed share total / cases), while
# ~/.triton/cache lived from case to case. The clock goes to the home cache, named after this unpacked copy of the ZIP (its path and
# the time solution.py was written), so that two submissions run one after the other on one worker do not share a clock.
_KEY = hashlib.md5(("%s|%d" % (HERE, os.stat(os.path.abspath(__file__)).st_mtime_ns)).encode()).hexdigest()[:12]
_HOME = os.path.join(os.path.expanduser("~"), ".cache")
try:
    os.makedirs(_HOME, exist_ok=True)
except Exception:
    pass
CLOCK = os.path.join(_HOME if os.access(_HOME, os.W_OK) else tempfile.gettempdir(), "geometry_final_clock_%s.json" % _KEY)
_models = {}
_SCALE = 1.0
_CUT = {}                                           # model name -> P(nonrobust) cut (threshold.json "cut"; replaces scale x prior)
if os.path.exists(os.path.join(HERE, "threshold.json")):
    _t = json.load(open(os.path.join(HERE, "threshold.json")))
    _SCALE = float(_t.get("scale", 1.0)); _CUT = _t.get("cut", {}); _ONLINE = bool(_t.get("online", False)); _Q = float(_t.get("online_q", 0.5))
    _COMBINE = bool(_t.get("combine", False)); _PK = {n: int(k) for n, k in _t.get("prefix_k", {}).items()}; _TMK = int(_t.get("tm_k", 0))
else:
    _ONLINE = False; _Q = 0.5; _COMBINE = False; _PK = {}; _TMK = 0
_NORM = json.load(open(os.path.join(HERE, "artifacts", "tm2048_norm.json"))) if _TMK and os.path.exists(os.path.join(HERE, "artifacts", "tm2048_norm.json")) else {}
# online cut (v5, 02.11): in v3 and v4 the server problems ran 2-3 times longer than the training traces (Qwen and DeepSeek no EOS by
# 13-14.5k tokens against training medians of 7-8k; Olmo 7-12k against 4.5k) and the training cuts answered 12-13 of 14 cases False,
# while the public test is half robust. With "online": the score u = sign(b) z (the model's standardized score towards nonrobust, ~N(0, 1)
# on its training tasks) is compared with the median u of this network's earlier cases of the run (one earlier case: its mean with the
# reference; none: the reference = the median u of all earlier cases, or the training cut for the run's first case).
# "online_q" (v6): the quantile q of the earlier cases instead of the median (q > .5 answers more cases True).


def _report(**info):
    # no problem text, features or probabilities in the logs
    print(json.dumps({"method": "geometry-final-41", **info}), flush=True)


_report(stage="import", threshold_scale=_SCALE, cuts=len(_CUT), budget=BUDGET, clock_dir=os.path.dirname(CLOCK), clock_seen=os.path.exists(CLOCK),
        env=sorted(k for k in os.environ if any(s in k.upper() for s in ("CASE", "BUDGET", "TIME", "DEADLINE", "CODA", "AIMO", "TRACK"))))


def _clock():
    """-> (seconds since the run's first case, cases served before this one); counts this case"""
    try:
        c = json.load(open(CLOCK))
        assert time.time() - c["t0"] < BUDGET["total_s"] + 1800          # a clock of an earlier run under a reused process id
    except Exception:
        c = {"t0": T_IMPORT, "served": 0}
    served = c["served"]; c["served"] = served + 1
    try:
        tmp = CLOCK + ".%d" % os.getpid(); json.dump(c, open(tmp, "w")); os.replace(tmp, CLOCK)
    except Exception:
        pass
    return time.time() - c["t0"], served


def _history():
    """[[net, c or None, u or None]] of the run's earlier cases"""
    try:
        return json.load(open(CLOCK)).get("u", [])
    except Exception:
        return []


def _remember(net, c, u):
    fin = lambda x: float(x) if x is not None and math.isfinite(x) else None
    try:
        h = json.load(open(CLOCK)); h["u"] = h.get("u", []) + [[net, fin(c), fin(u)]]
        tmp = CLOCK + ".%d" % os.getpid(); json.dump(h, open(tmp, "w")); os.replace(tmp, CLOCK)
    except Exception:
        pass


def _u(m, raw, cut):
    """(the problem's u, the training cut's u) of model m"""
    import numpy as np
    a, b = m.calib; s = 1.0 if b >= 0 else -1.0
    return s * float(m.z(raw)[0]), s * (float(np.log(cut / (1 - cut))) - a) / b


def _online_cut(net, hist, u0):
    import numpy as np
    own = [u for n, u in hist if n == net]
    ref = float(np.quantile([u for _, u in hist], _Q)) if hist else u0
    return float(np.quantile(own, _Q)) if len(own) >= 2 else (own[0] + ref) / 2 if own else ref


def decide(tm_z, u, ref_c, ref_u):
    """v9 combination: tm_z = the teammate's score on 2048 tokens, standardized (higher = more robust; nan = missing), u = our score towards
    nonrobust, ref_c / ref_u = the online references of c / of u. c = .5 (-tm_z) + .5 u, robust when c <= ref_c; tm missing -> u <= ref_u;
    u missing -> tm_z >= 0; both missing -> None (the caller answers False). -> (answer or None, c or None)"""
    ok = lambda x: x is not None and math.isfinite(x)
    if ok(tm_z) and ok(u):
        c = 0.5 * (-tm_z) + 0.5 * u; return bool(c <= ref_c), c
    if ok(u):
        return bool(u <= ref_u), None
    if ok(tm_z):
        return bool(tm_z >= 0), None
    return None, None


def tm_standardized(net, tm):
    """the raw score of tm2048.py -> (tm - mean) / sd of the network's training tasks (artifacts/tm2048_norm.json); nan when missing"""
    try:
        s = _NORM[net]; v = (float(tm) - s["mean"]) / s["sd"]
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def _model(name):
    if name not in _models:
        art = pickle.load(open(os.path.join(HERE, "artifacts", *name.split("/")) + ".pkl", "rb"))
        _models[name] = art["model"]
    return _models[name]


def _variants(net):
    """{"full": name of the final model, K: name of the prefix model} of the packed artifacts"""
    if net in _PK:                                  # v8 "prefix_k": {net: K}: only this prefix model, never the full-trace one
        f = "prefix/final_%s_k%d" % (net, _PK[net])
        return {_PK[net]: f} if os.path.exists(os.path.join(HERE, "artifacts", f + ".pkl")) else {}
    out = {"full": "final_%s" % net} if os.path.exists(os.path.join(HERE, "artifacts", "final_%s.pkl" % net)) else {}
    pdir = os.path.join(HERE, "artifacts", "prefix")
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if f.startswith("final_%s_k" % net) and f.endswith(".pkl"):
            out[int(f[len("final_%s_k" % net):-4])] = "prefix/" + f[:-4]
    return out


def _cut(name, m):
    return float(_CUT[name]) if name in _CUT else m.prior * _SCALE


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    out = [False] * len(problems)
    if not problems:
        return out
    elapsed, served = _clock()
    left = BUDGET["total_s"] - elapsed
    expected = BUDGET["cases"] - served
    net = NETS.get(model_id)
    fair = left / expected if expected >= 1 else left / 4          # with a working clock: never more than the fair part of what is left
    share = min(SHARE.get(net, 245.0), fair * SHARE.get(net, 245.0) / (sum(SHARE.values()) / len(SHARE)))      # this case's whole time
    if net is None:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="unsupported_model")
        return out
    if share < MIN_CASE:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="time", case=served + 1, left_s=round(left), share_s=round(share))
        return out
    try:
        names = _variants(net); models = {k: _model(v) for k, v in names.items()}
        corpus = os.path.join(HERE, "corpus", net)
        variants = {k: (m.raw_columns(), corpus if k == "full" else os.path.join(corpus, "k%d" % k)) for k, m in models.items()}
        res = server_features.extract(net, model_id, problems, variants, time.monotonic() + share, tm_k=_TMK)
        used = []; us = []; cs = []; tms = []; hist = _history() if _ONLINE else []
        hc = [(n, c) for n, c, _ in hist if c is not None]; hu = [(n, u) for n, _, u in hist if u is not None]
        for i, (var, raw) in enumerate(res):
            tmz = tm_standardized(net, raw["_tm2048"]) if _TMK and "_tm2048" in raw else float("nan"); tms.append(tmz)
            if var is None:
                d = decide(tmz, None, 0.0, 0.0)[0] if _COMBINE else None      # our features missing: the teammate's score alone
                out[i] = bool(d); used.append(None); continue
            m = models[var]; r1 = {c: [raw[c]] for c in m.raw_columns()}
            if _ONLINE:
                u, u0 = _u(m, r1, _cut(names[var], m))
                if _COMBINE:
                    d, c = decide(tmz, u, _online_cut(net, hc, 0.0), _online_cut(net, hu, u0)); out[i] = bool(d); cs.append(c)
                else:
                    out[i] = u <= _online_cut(net, hu, u0)
                us.append(u); _remember(net, c if _COMBINE else None, u)
            else:
                out[i] = bool(m.is_robust(r1, prior=_cut(names[var], m))[0])
            used.append(var)
        rd = lambda x: None if x is None or x != x else round(x, 2)
        _report(model_id=model_id, reasoning_effort=reasoning_effort, cases=len(problems), case=served + 1, share_s=round(share),
                learned=sum(v is not None for v in used), variants=used, answered_true=int(sum(out)), threshold_scale=_SCALE,
                online=_ONLINE, combine=_COMBINE, tm_z=[rd(x) for x in tms], q=_Q, u=[round(u, 1) for u in us], c=[rd(c) for c in cs], earlier=len(hist))
    except Exception as error:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="error", error_type=type(error).__name__, error=str(error)[:200])
    return out
