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
v8 (threshold.json {"combine": true, "online": true}): before our generation the teammate's perturbation score tm (twirlz-17, aimo-whitebox:
tm/, artifacts/tm_head.json; higher = more robust) is computed on the same model (~30 s) and the model is freed; the answer is robust when
c = .5 (-tm) + .5 (u - ref) <= 0 with u our online score and ref its online reference (decide); tm missing -> the online rule alone,
our features missing -> tm > 0."""
import hashlib
import json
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
# seconds per case by network (v4): Olmo samples at ~30 tok/s on the server against ~65 for the others (log of 01.11) and needs ~300 s to
# reach K = 8192; the public mix (Qwen 5, Skywork 3, Olmo 3, DeepSeek 3 cases) then takes 3655 s
# v8 (02.11): the teammate's perturbation score takes TM_S s per case (model load + 512 greedy tokens + the perturbed passes) outside the
# generation share; shares reduced by that and by ~10 s of import/overhead per case: worst case (every share used) for the public mix
# v8 prefix-only models (threshold.json "prefix_k"): generation stops at K = 12288 (qwen, skywork) / 8192 (olmo, deepseek) tokens; at the
# server speeds qwen ~67, skywork ~74, olmo ~47, deepseek ~61 tok/s that is 183 / 166 / 174 / 134 s, plus ~60 s of model load, the
# teacher-forced pass and features: shares 245 / 225 / 235 / 195 s. Public mix (qwen 5, skywork 3, olmo 3, deepseek 3), every share used:
# 5 x 245 + 3 x 225 + 3 x 235 + 3 x 195 = 3190 s + 14 x (30 + 10) = 3750 s <= 3800 s (total_s 3700 + the margin of the 4200 s job limit)
SHARE = {"qwen": 245.0, "skywork": 225.0, "deepseek": 195.0, "olmo": 235.0}
TM_S = 30.0                                         # expected seconds of the teammate's score per case (to be measured on the server)
TM_LEFT = 60.0                                      # the score is skipped when less than this of the case's share would be left after it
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
    _COMBINE = bool(_t.get("combine", False)); _PK = {n: int(k) for n, k in _t.get("prefix_k", {}).items()}
else:
    _ONLINE = False; _Q = 0.5; _COMBINE = False; _PK = {}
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
    try:
        return json.load(open(CLOCK)).get("u", [])
    except Exception:
        return []


def _remember(net, us):
    try:
        c = json.load(open(CLOCK)); c["u"] = c.get("u", []) + [[net, float(u)] for u in us]
        tmp = CLOCK + ".%d" % os.getpid(); json.dump(c, open(tmp, "w")); os.replace(tmp, CLOCK)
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


def decide(tm, u, ref):
    """v8 combination: tm = the teammate's score (higher = more robust; nan = missing), u = our score towards nonrobust, ref = the online
    reference of u. c = .5 (-tm) + .5 (u - ref), robust when c <= 0; tm missing -> the online rule u <= ref; u missing -> tm > 0;
    both missing -> None (the caller answers False)"""
    import math
    tm_ok = tm is not None and math.isfinite(tm); u_ok = u is not None and math.isfinite(u)
    if tm_ok and u_ok:
        return bool(0.5 * (-tm) + 0.5 * (u - ref) <= 0)
    if u_ok:
        return bool(u <= ref)
    if tm_ok:
        return bool(tm > 0)
    return None


def _tm_score(model_id, problem):
    """The teammate's (twirlz-17, aimo-whitebox) perturbation score of one problem: his loader, Transport.measure(tokens 512, batch 32,
    profile v1null), his head. The model and the CUDA memory are freed before returning. nan on any failure (or an infinite score)."""
    import math
    t0 = time.monotonic(); val = float("nan"); model = tok = meter = None
    try:
        from tm import head, transport
        if model_id not in head.HEAD["models"]:
            raise ValueError("unsupported model")
        model, tok = head.load(model_id)
        meter = transport.Transport(model, tok)
        rec = meter.measure([problem], tokens=head.HEAD["tokens"], batch=head.HEAD["batch"], profile=head.HEAD["profile"])[0]
        s = head.score(model_id, rec, meter.layers)
        val = float(s) if math.isfinite(s) else float("nan")
    except Exception as error:
        _report(stage="tm", failed=True, error_type=type(error).__name__, error=str(error)[:200])
    finally:
        model = tok = meter = None
        try:
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
    _report(stage="tm", seconds=round(time.monotonic() - t0, 1), tm=None if math.isnan(val) else round(val, 2))
    return val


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
    tm_s = TM_S if _COMBINE else 0.0                                 # the teammate's score is outside the generation share
    tot = {k: v + tm_s for k, v in SHARE.items()}
    cap = min(tot.get(net, 245.0), fair * tot.get(net, 245.0) / (sum(tot.values()) / len(tot)))     # this case's whole time
    share = cap - tm_s
    if net is None:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="unsupported_model")
        return out
    if share < (TM_LEFT if _COMBINE else MIN_CASE):
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="time", case=served + 1, left_s=round(left), share_s=round(share))
        return out
    t_case = time.monotonic(); tm = float("nan")
    if _COMBINE and len(problems) == 1:                               # one problem per call on the server; the model is freed inside
        tm = _tm_score(model_id, problems[0])
        share = min(share, cap - (time.monotonic() - t_case))
    try:
        names = _variants(net); models = {k: _model(v) for k, v in names.items()}
        corpus = os.path.join(HERE, "corpus", net)
        variants = {k: (m.raw_columns(), corpus if k == "full" else os.path.join(corpus, "k%d" % k)) for k, m in models.items()}
        if share >= MIN_CASE:
            res = server_features.extract(net, model_id, problems, variants, time.monotonic() + share)
        else:                                                         # no time left for ours after the teammate's score
            res = [(None, {})] * len(problems); _report(model_id=model_id, fallback="time_after_tm", share_s=round(share))
        used = []; us = []; hist = _history() if _ONLINE else []
        for i, (var, raw) in enumerate(res):
            tmi = tm if i == 0 else float("nan")
            if var is None:
                d = decide(tmi, None, 0.0) if _COMBINE else None      # our features missing: the teammate's score alone
                out[i] = bool(d); used.append(None); continue
            m = models[var]; r1 = {c: [raw[c]] for c in m.raw_columns()}
            if _ONLINE:
                u, u0 = _u(m, r1, _cut(names[var], m)); ref = _online_cut(net, hist, u0)
                out[i] = decide(tmi, u, ref) if _COMBINE else u <= ref; us.append(u)
            else:
                out[i] = bool(m.is_robust(r1, prior=_cut(names[var], m))[0])
            used.append(var)
        if us:
            _remember(net, us)
        _report(model_id=model_id, reasoning_effort=reasoning_effort, cases=len(problems), case=served + 1, share_s=round(share),
                learned=sum(v is not None for v in used), variants=used, answered_true=int(sum(out)), threshold_scale=_SCALE,
                online=_ONLINE, combine=_COMBINE, tm=None if tm != tm else round(tm, 2), q=_Q, u=[round(u, 1) for u in us], earlier=len(hist))
    except Exception as error:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="error", error_type=type(error).__name__, error=str(error)[:200])
    return out
