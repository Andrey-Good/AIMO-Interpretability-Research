"""Exp 41: the submission folder solutions/geometry-final from the final models, and its CPU checks.
  pack   copies aimo_final.py and the main pickles final_<net>.pkl of experiments/geometry/final-models into the folder, writes small.txt
         and the ZIP dist/geometry-final.zip (allowlist FILES: the entry, the model classes, the feature pipeline and the copies of its scripts, the corpus references)
  check  (1) the ZIP unpacked into a temporary folder imports in a clean interpreter and answers False for every problem while
             server_features is not implemented, and False for an unknown model_id;
         (2) with server_features replaced by the feature tables of the 209 training tasks, are_robust gives the answers of
             final-models/final_predictions.csv for every network (the model layer of the submission = the fitted models);
         (3) leak scan: the ZIP holds the allowlist only, and no 25-character window of a closed problem text (texts.json) occurs in
             any of its files.
  skywork=<tag>  another Skywork model: final-models/final_skywork_<tag>.pkl (e.g. sum3 of final_sum3.py) goes into the ZIP as
         artifacts/final_skywork.pkl, the ZIP is dist/geometry-final-<tag>.zip; the main ZIP, the folder's artifacts/ and
         final_skywork.pkl stay as they are (the other three networks: their main pickles). Without it: the main models (L3 for Skywork).
  scale=<s>  the leaderboard threshold variants (01.11): threshold.json {"scale": s} goes into the ZIP, solution.py then answers
         False when P(nonrobust) > s * prior; the ZIP is dist/geometry-final[-<tag>]-x<s>.zip; check (2) compares with the
         pickles' own P against s * prior (final_predictions.csv holds the answers at s = 1 only).
  probe  dist/probe-all-true.zip from solutions/probe-all-true (every answer True: its score is the share of robust cases in the test)
         and its check (clean import, all True, leak scan).
  v=<n>  a version suffix -v<n> of the ZIP name (v=2: the server code with the deadline-bounded steps of 01.11, evening).
usage: pack41.py pack [skywork=<tag>] [scale=<s>] [v=<n>] | check [skywork=<tag>] [scale=<s>] [v=<n>] | probe"""
import os, sys, shutil, zipfile, tempfile, subprocess, csv, json, re, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FM = os.path.join(ROOT, "experiments", "geometry", "final-models"); SOL = os.path.join(ROOT, "solutions", "geometry-final")
ZIP = os.path.join(ROOT, "dist", "geometry-final.zip")
TEXTS = r"A:\Datasets\AIMO\lastlayer\texts.json"
NETS = ("deepseek", "qwen", "olmo", "skywork")
FEATCODE = ["build_table.py", "new_feats04.py", "shape05.py", "text_units07.py", "feats08.py", "feats10.py", "junk12.py", "mathop12.py",
            "answer13.py", "clusters14.py", "static14.py", "graph14.py", "split16.py", "noopwidth16.py", "features.py", "text32.py",
            "main_model.py", "lastlayer/extra19.py", "lastlayer/to_geom.py"]
CORPUS = {"deepseek": ["stats.npz", "types6.npy"]}
CORPUS.update({t: ["stats.npz", "types6.npy", "calib.json", "axes.npz", "km.npz", "columns.json"] for t in ("olmo", "skywork", "qwen")})
FILES = (["solution.py", "aimo_final.py", "server_features.py", "featpipe.py", "olmo_prompt.json", "small.txt"] + ["artifacts/final_%s.pkl" % t for t in NETS]
         + ["featcode/" + os.path.basename(f) for f in FEATCODE] + ["corpus/%s/%s" % (t, f) for t in NETS for f in CORPUS[t]])


def copy_featcode():
    os.makedirs(os.path.join(SOL, "featcode"), exist_ok=True)
    for f in FEATCODE:
        shutil.copy(os.path.join(HERE, f), os.path.join(SOL, "featcode", os.path.basename(f)))


def zip_of(skywork=None, scale=None, v=None):
    if skywork is None and scale is None and v is None:
        return ZIP
    return os.path.join(ROOT, "dist", "geometry-final%s%s%s.zip" % ("" if skywork is None else "-" + skywork, "" if scale is None else "-x" + scale,
                                                                   "" if v is None else "-v" + v))


def files_of(scale=None):
    return FILES + ([] if scale is None else ["threshold.json"])


def source(f, skywork=None):
    """the file packed as f: the folder's file; with a Skywork variant the artifacts come from final-models directly"""
    if skywork is not None and f.startswith("artifacts/"):
        t = f[len("artifacts/final_"):-len(".pkl")]
        return os.path.join(FM, "final_%s%s.pkl" % (t, "_" + skywork if t == "skywork" else ""))
    return os.path.join(SOL, f)


def pack(skywork=None, scale=None, v=None):
    os.makedirs(os.path.join(SOL, "artifacts"), exist_ok=True); copy_featcode()
    shutil.copy(os.path.join(FM, "aimo_final.py"), os.path.join(SOL, "aimo_final.py"))
    if skywork is None:
        for t in NETS:
            shutil.copy(os.path.join(FM, "final_%s.pkl" % t), os.path.join(SOL, "artifacts", "final_%s.pkl" % t))
    open(os.path.join(SOL, "small.txt"), "w").write("Small Model Track\n")
    zp = zip_of(skywork, scale, v); os.makedirs(os.path.dirname(zp), exist_ok=True)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(source(f, skywork), f)
        if scale is not None:
            z.writestr("threshold.json", json.dumps({"scale": float(scale)}))
    print("packed %s: %s (%.0f KB)" % (zp, ", ".join(files_of(scale)), os.path.getsize(zp) / 1024))
    print("artifacts/final_skywork.pkl <- %s; threshold scale %s" % (os.path.relpath(source("artifacts/final_skywork.pkl", skywork), ROOT), scale or 1))


def table_raw():
    """{net: (task ids, {column: values})} from the tables the models were fitted on"""
    sys.path.insert(0, HERE); sys.path.insert(0, FM)
    import final41 as F, final_models41 as FM41, main_model as MM, qwen_model as QM
    out = {}
    for t in NETS:
        w = F.world(t); ids = list(w["c"]["ids"])
        if t == "deepseek":
            raw = {c: w["X8"][:, j] for j, c in enumerate(FM41.R8C + ["moment"])}
        elif t == "qwen":
            raw = {c: w["X3"][:, j] for j, c in enumerate(QM.INPUTS)}
        else:
            raw = FM41.pool_raw(t)[1]
        out[t] = (ids, raw)
    return out


PROBE = r'''
import sys, json
sys.path.insert(0, sys.argv[1]); import solution
r = {"deepseek": solution.are_robust("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default", ["p1", "p2"]),
     "unknown": solution.are_robust("someone/else", "default", ["p1"]), "empty": solution.are_robust("Qwen/Qwen3.5-4B", "low", [])}
print("RESULT " + json.dumps(r))
'''


def leak_scan(zp, width=25):
    """-> (closed texts, windows, hits): 25-character windows (>= 10 letters) of the closed problem texts found in a file of the ZIP"""
    T = json.load(open(TEXTS, encoding="utf-8")); win = set()
    for t in T.values():
        for k in range(max(0, len(t) - width + 1)):
            u = t[k:k + width]
            if len(re.findall(r"[A-Za-z]", u)) >= 10:
                win.add(u)
    hits = []
    with zipfile.ZipFile(zp) as z:
        for f in z.namelist():
            s = z.read(f).decode("utf-8", errors="replace")
            hits += [(f, k) for k in range(max(0, len(s) - width + 1)) if s[k:k + width] in win]
    return len(T), len(win), hits


def check(skywork=None, scale=None, v=None):
    d = tempfile.mkdtemp(prefix="geomfinal_"); ZIP = zip_of(skywork, scale, v); print("checking", ZIP)
    zipfile.ZipFile(ZIP).extractall(d); assert sorted(zipfile.ZipFile(ZIP).namelist()) == sorted(files_of(scale))
    p = subprocess.run([sys.executable, "-I", "-c", PROBE, d], capture_output=True, text=True, cwd=d)
    res = json.loads([l for l in p.stdout.splitlines() if l.startswith("RESULT ")][0][7:])
    ok1 = res["unknown"] == [False] and res["empty"] == [] and len(res["deepseek"]) == 2 and all(type(x) is bool for x in res["deepseek"])
    print("(1) clean import from the ZIP (no GPU model here: the feature step fails and answers False):", res, "->", "OK" if ok1 else "FAIL")
    sys.path.insert(0, d); import solution, server_features
    pred = {}
    for r in csv.DictReader(open(os.path.join(FM, "final_predictions.csv"), encoding="utf-8")):
        pred.setdefault(r["network"], {}).setdefault(r["version"], {})[r["task_id"]] = r["answer_is_robust"] == "True"
    ok2 = True
    real = server_features.extract
    for t, (ids, raw) in table_raw().items():
        server_features.extract = lambda net, mid, probs, cols, dl, raw=raw: ({c: raw[c] for c in cols}, [True] * len(probs))
        mid = {v: k for k, v in solution.NETS.items()}[t]; ans = solution.are_robust(mid, "default", ids)
        m = solution._model(t); v = m.version
        if scale is None:
            ref = [pred[t][v][i] for i in ids]; what = "final_predictions.csv"
        else:
            src = pickle.load(open(source("artifacts/final_%s.pkl" % t, skywork), "rb"))["model"]
            ref = list(src.proba({c: raw[c] for c in src.raw_columns()}) <= src.prior * float(scale)); what = "P <= %s * prior" % scale
        same = sum(a == b for a, b in zip(ans, ref)); ok2 &= same == len(ids) and solution._SCALE == float(scale or 1)
        print("(2) %-8s %-18s answers equal to %s: %d / %d; answered True %d" % (t, v, what, same, len(ids), sum(ans)))
    server_features.extract = real
    nt, nw, hits = leak_scan(ZIP); ok3 = not hits
    print("(3) leak scan: %d files = the allowlist; %d closed texts, %d windows of 25 characters; found %d%s -> %s" % (
        len(files_of(scale)), nt, nw, len(hits), "" if ok3 else " in " + ", ".join(sorted({f for f, _ in hits})), "OK" if ok3 else "FAIL"))
    print("check", "OK" if ok1 and ok2 and ok3 else "FAIL")
    shutil.rmtree(d, ignore_errors=True)


PROBE_DIR = os.path.join(ROOT, "solutions", "probe-all-true"); PROBE_ZIP = os.path.join(ROOT, "dist", "probe-all-true.zip")
PROBE_RUN = r'''
import sys, json
sys.path.insert(0, sys.argv[1]); import solution
ids = ["deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "Qwen/Qwen3.5-4B", "allenai/Olmo-3-7B-Think", "Skywork/Skywork-OR1-Math-7B", "someone/else"]
print("RESULT " + json.dumps({m: solution.are_robust(m, "default", ["p1", "p2", "p3"]) for m in ids} | {"empty": solution.are_robust(ids[0], "low", [])}))
'''


def probe():
    with zipfile.ZipFile(PROBE_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("solution.py", "small.txt"):
            z.write(os.path.join(PROBE_DIR, f), f)
    d = tempfile.mkdtemp(prefix="probe_"); zipfile.ZipFile(PROBE_ZIP).extractall(d)
    p = subprocess.run([sys.executable, "-I", "-c", PROBE_RUN, d], capture_output=True, text=True, cwd=d)
    res = json.loads([l for l in p.stdout.splitlines() if l.startswith("RESULT ")][0][7:])
    ok1 = res.pop("empty") == [] and all(v == [True] * 3 for v in res.values())
    nt, nw, hits = leak_scan(PROBE_ZIP)
    print("packed %s (%d bytes); clean import, all True: %s; leak scan %d hits -> %s" % (
        PROBE_ZIP, os.path.getsize(PROBE_ZIP), ok1, len(hits), "OK" if ok1 and not hits else "FAIL"))
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    {"pack": pack, "check": check, "featcode": copy_featcode, "probe": probe}[sys.argv[1]](**dict(a.split("=", 1) for a in sys.argv[2:]))
