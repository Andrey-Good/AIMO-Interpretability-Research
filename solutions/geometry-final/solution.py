"""Codabench Small Model Track entry for the final models of exp 41 (experiments/geometry/final-models, 41-final-models).

For each model_id: the artifact artifacts/final_<net>.pkl (aimo_final.Final). server_features.extract generates the reasoning on the
GPU as in the training traces, takes the last layer and computes the raw feature columns the model needs (featpipe.py: the feature
scripts of the training tables in featcode/, the training corpus references in corpus/<net>/); Final.is_robust answers False (nonrobust) when the calibrated P(nonrobust) > the training share of
.20 nonrobust (the balanced decision of exp 41: the test is about half nonrobust, val-sample 19 of 28).
Swapping a model = replacing artifacts/final_<net>.pkl by another pickle of experiments/geometry/final-models (e.g. final_<net>_alt.pkl),
as long as server_features computes its raw_columns().
A problem without features (no EOS in its time share, an error) is answered False.
Optional threshold.json {"scale": s} next to this file: answer False when P(nonrobust) > s * prior (s = 1 without the file; the
leaderboard threshold variants of 01.11: s = 0.5 flags more problems as nonrobust, s = 2 and 3 fewer)."""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aimo_final  # noqa: F401  the pickles refer to aimo_final.*
import server_features

NETS = {"deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "deepseek", "Qwen/Qwen3.5-4B": "qwen", "allenai/Olmo-3-7B-Think": "olmo",
        "Skywork/Skywork-OR1-Math-7B": "skywork"}
# The whole prediction run shares one 3600 s limit (all model / effort groups); 300 s are kept for the ingestion around us, the
# imports and the return (150 s until 01.11: a Small Track run failed without logs, probably the limit).
_DEADLINE = time.monotonic() + 3300
_models = {}
_SCALE = 1.0
if os.path.exists(os.path.join(HERE, "threshold.json")):
    _SCALE = float(json.load(open(os.path.join(HERE, "threshold.json")))["scale"])


def _report(**info):
    # no problem text, features or probabilities in the logs
    print(json.dumps({"method": "geometry-final-41", **info}), flush=True)


_report(stage="import", threshold_scale=_SCALE, budget_s=3300)


def _model(net):
    if net not in _models:
        art = pickle.load(open(os.path.join(HERE, "artifacts", "final_%s.pkl" % net), "rb"))
        _models[net] = art["model"]
    return _models[net]


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    out = [False] * len(problems)
    if not problems:
        return out
    net = NETS.get(model_id)
    if net is None:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="unsupported_model")
        return out
    try:
        model = _model(net)
        raw, ok = server_features.extract(net, model_id, problems, model.raw_columns(), _DEADLINE)
        ans = model.is_robust(raw, prior=model.prior * _SCALE)
        out = [bool(a) and bool(k) for a, k in zip(ans, ok)]
        _report(model_id=model_id, reasoning_effort=reasoning_effort, cases=len(problems), learned=int(sum(ok)),
                answered_true=int(sum(out)), version=model.version, threshold_scale=_SCALE)
    except Exception as error:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback="error", error_type=type(error).__name__)
    return out
