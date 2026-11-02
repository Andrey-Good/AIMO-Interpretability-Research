"""Codabench Small Model Track entry v10-fast (exp 41 line, after exp 49/50): the teammate's perturbation score (twirlz-17, aimo-whitebox:
tm/, artifacts/tm_head.json) computed on the first 2048 tokens of the model's OWN sampled reasoning, and nothing else.
Why: on the organizers' labels our prefix-8192 part adds +.04 AUC to this score (within noise) but takes most of the time; the organizers
break ties by average runtime.
Per case: load the model (same process, no second load), sample the reasoning with the organizers' settings, stop after 2048 new tokens
(or at EOS: the whole trace), tm2048.tm_score, standardize per network (artifacts/tm2048_norm.json: mean and sd over the training tasks) to
tm_z (higher = more robust). No feature pipeline, no prefix model, no pickles.
Answer: robust (True) when -tm_z <= ref_c, i.e. tm_z >= the median of the tm_z of this network's earlier cases of the run (the same orientation
as v9, c = -tm_z); the run's first case of a network: ref = 0 (the training mean of tm_z). The earlier tm_z live in a small file in ~/.cache
named after this unpacked copy (the server runs every case in a fresh process); the file is reset when the last case is older than
RUN_GAP seconds.
Fallback (tm missing: model error, OOM, out of time, a reasoning shorter than 16 tokens, unknown model_id): True. The training share of
robust on the organizers' labels is ~72% (train-main-v2: 31 of 43), the public test is about half robust, so True is at least a coin
flip in either case and never worse than False.
Time: a case is bounded by CASE_S seconds of its own and by what is left of total_s (budget.json overrides TOTAL_S / CASE_S); with less
than MIN_CASE seconds left the case answers True at once."""
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time

T_IMPORT = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

NETS = {"deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "deepseek", "Qwen/Qwen3.5-4B": "qwen", "allenai/Olmo-3-7B-Think": "olmo",
        "Skywork/Skywork-OR1-Math-7B": "skywork"}
TOTAL_S = 3700.0                    # the job limit is 4200 s with a margin (log of 01.11)
CASE_S = 240.0                      # one case never takes more (estimates: 45-60 s); 14 x 250 s = 3500 s even if every case hits it
MIN_CASE = 60.0                     # (v12: generation stops at K = 512 tokens, fast_k.json; norms artifacts/tm512_norm.json)
RUN_GAP = 900.0
if os.path.exists(os.path.join(HERE, "budget.json")):
    _b = json.load(open(os.path.join(HERE, "budget.json"))); TOTAL_S = float(_b.get("total_s", TOTAL_S)); CASE_S = float(_b.get("case_s", CASE_S))
_KEY = hashlib.md5(("%s|%d" % (HERE, os.stat(os.path.abspath(__file__)).st_mtime_ns)).encode()).hexdigest()[:12]
_HOME = os.path.join(os.path.expanduser("~"), ".cache")
try:
    os.makedirs(_HOME, exist_ok=True)
except Exception:
    pass
CLOCK = os.path.join(_HOME if os.access(_HOME, os.W_OK) else tempfile.gettempdir(), "geometry_fast_clock_%s.json" % _KEY)
_FK = json.load(open(os.path.join(HERE, "fast_k.json"))) if os.path.exists(os.path.join(HERE, "fast_k.json")) else {}
_K = int(_FK.get("k", 2048))     # v12: 512
RAW_RULE = _FK.get("rule") == "raw"     # v13: the teammate's own rule on the raw score: robust when tm > his threshold (artifacts/tm_head.json, 0); no history
METHOD = "geometry-fast-14" if _FK.get("greedy") else "geometry-fast-13" if RAW_RULE else "geometry-fast-10"
THRESHOLD = float(json.load(open(os.path.join(HERE, "artifacts", "tm_head.json")))["threshold"]) if RAW_RULE else 0.0
_NORM = json.load(open(os.path.join(HERE, "artifacts", "tm%d_norm.json" % _K)))


def _report(**info):
    # no problem text, features or scores of other cases in the logs
    print(json.dumps({"method": METHOD, **info}), flush=True)


def _load_run():
    """the run's state {"t0", "last", "tm": [[net, tm_z]]}; a new run when the file is missing, unreadable or the last case is older than RUN_GAP"""
    now = time.time()
    try:
        c = json.load(open(CLOCK))
        assert now - c["last"] < RUN_GAP and now - c["t0"] < TOTAL_S + 1800
    except Exception:
        c = {"t0": T_IMPORT, "last": now, "tm": []}
    return c


def _save_run(c):
    c["last"] = time.time()
    try:
        tmp = CLOCK + ".%d" % os.getpid(); json.dump(c, open(tmp, "w")); os.replace(tmp, CLOCK)
    except Exception:
        pass


def tm_standardized(net, tm):
    """the raw score of tm2048.py -> (tm - mean) / sd of the network's training tasks (artifacts/tm2048_norm.json); nan when missing"""
    try:
        s = _NORM[net]; v = (float(tm) - s["mean"]) / s["sd"]
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def decide(tm_z, earlier):
    """tm_z: standardized score (higher = more robust; nan/None = missing); earlier: this network's earlier finite tm_z of the run.
    c = -tm_z, robust when c <= ref_c, ref_c = the median of the earlier c = -median(earlier tm_z); no earlier case: 0.
    tm missing -> True. -> (answer, ref_c)"""
    ref_c = -float(statistics.median(earlier)) if earlier else 0.0
    if tm_z is None or not math.isfinite(tm_z):
        return True, ref_c
    return bool(-tm_z <= ref_c), ref_c


def decide_raw(tm):
    """v13: his rule bool(s > threshold) on the raw score; nan / None / inf -> True (fallback)"""
    if tm is None or not math.isfinite(tm):
        return True
    return bool(tm > THRESHOLD)


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    out = [True] * len(problems)
    if not problems:
        return out
    net = NETS.get(model_id)
    if net is None:
        _report(model_id=model_id, cases=len(problems), fallback="unsupported_model"); return out
    run = _load_run(); elapsed = time.time() - run["t0"]; left = TOTAL_S - elapsed
    case_s = min(CASE_S * len(problems), left - 30)
    if case_s < MIN_CASE:
        _save_run(run); _report(model_id=model_id, cases=len(problems), fallback="time", left_s=round(left)); return out
    t_ext = time.monotonic()
    try:
        import server_features
        res = server_features.extract(net, model_id, problems, time.monotonic() + case_s)
        earlier = [z for n, z in run["tm"] if n == net]; n_earlier = len(earlier); zs = []; tims = []; raws = []
        for i, (raw, tim) in enumerate(res):
            z = tm_standardized(net, raw); ans, ref_c = decide(z, earlier)
            if RAW_RULE:
                ans = decide_raw(raw)
            out[i] = ans; raws.append(raw if isinstance(raw, float) else float("nan")); zs.append(z); tims.append(tim)
            if math.isfinite(z) and not RAW_RULE:
                earlier = earlier + [z]; run["tm"].append([net, z])
        rd = lambda x: None if x is None or x != x else round(x, 2)
        _report(model_id=model_id, reasoning_effort=reasoning_effort, cases=len(problems), earlier_same_net=n_earlier,
                tm_z=[rd(z) for z in zs], tm_raw=[rd(r) for r in raws], rule="raw>%g" % THRESHOLD if RAW_RULE else "online median", answered_true=int(sum(out)), fallback_true=int(sum(z != z for z in zs)), ref_c=rd(ref_c), timing=tims,
                extract_s=round(time.monotonic() - t_ext, 1), case_seconds=round(time.time() - T_IMPORT, 1), elapsed_run_s=round(elapsed))
    except Exception as error:
        _report(model_id=model_id, cases=len(problems), fallback="error", error_type=type(error).__name__, error=str(error)[:200],
                case_seconds=round(time.time() - T_IMPORT, 1))
    _save_run(run)
    return out
