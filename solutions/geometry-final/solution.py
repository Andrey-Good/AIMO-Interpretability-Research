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
expected number, a quarter of the time left); with less than MIN_CASE seconds it answers at once, so that no case is skipped."""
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
BUDGET = {"total_s": 3420.0, "cases": 14}           # 3600 s of the FAQ minus 180 s for the ingestion around us
if os.path.exists(os.path.join(HERE, "budget.json")):
    BUDGET.update(json.load(open(os.path.join(HERE, "budget.json"))))
MIN_CASE = 75.0                                     # less than this left for a case -> answer without the model
CLOCK = os.path.join(tempfile.gettempdir(), "geometry_final_clock_%d.json" % os.getppid())
_models = {}
_SCALE = 1.0
if os.path.exists(os.path.join(HERE, "threshold.json")):
    _SCALE = float(json.load(open(os.path.join(HERE, "threshold.json")))["scale"])


def _report(**info):
    # no problem text, features or probabilities in the logs
    print(json.dumps({"method": "geometry-final-41", **info}), flush=True)


_report(stage="import", threshold_scale=_SCALE, budget=BUDGET, ppid=os.getppid(),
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


def _model(name):
    if name not in _models:
        art = pickle.load(open(os.path.join(HERE, "artifacts", name + ".pkl"), "rb"))
        _models[name] = art["model"]
    return _models[name]


def _variants(net):
    """{"full": final model, K: prefix model} of the packed artifacts"""
    out = {"full": _model("final_%s" % net)}
    pdir = os.path.join(HERE, "artifacts", "prefix")
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if f.startswith("final_%s_k" % net) and f.endswith(".pkl"):
            out[int(f[len("final_%s_k" % net):-4])] = _model(os.path.join("prefix", f[:-4]))
    return out


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    out = [False] * len(problems)
    if not problems:
        return out
    elapsed, served = _clock()
    left = BUDGET["total_s"] - elapsed
    expected = BUDGET["cases"] - served
    share = left / expected if expected >= 1 else left / 4
    net = NETS.get(model_id)
    if net is None:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="unsupported_model")
        return out
    if share < MIN_CASE:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="time", case=served + 1, left_s=round(left), share_s=round(share))
        return out
    try:
        models = _variants(net)
        corpus = os.path.join(HERE, "corpus", net)
        variants = {k: (m.raw_columns(), corpus if k == "full" else os.path.join(corpus, "k%d" % k)) for k, m in models.items()}
        res = server_features.extract(net, model_id, problems, variants, time.monotonic() + share)
        used = []
        for i, (var, raw) in enumerate(res):
            if var is None:
                used.append(None); continue
            m = models[var]
            ans = m.is_robust({c: [raw[c]] for c in m.raw_columns()}, prior=m.prior * _SCALE)
            out[i] = bool(ans[0]); used.append(var)
        _report(model_id=model_id, reasoning_effort=reasoning_effort, cases=len(problems), case=served + 1, share_s=round(share),
                learned=sum(v is not None for v in used), variants=used, answered_true=int(sum(out)), threshold_scale=_SCALE)
    except Exception as error:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="error", error_type=type(error).__name__, error=str(error)[:200])
    return out
