"""Exp 41: the submission folder solutions/geometry-final from the final models, and its CPU checks.
  pack   copies aimo_final.py and the main pickles final_<net>.pkl of experiments/geometry/final-models into the folder, writes small.txt
         and the ZIP dist/geometry-final.zip (allowlist: solution.py, aimo_final.py, server_features.py, small.txt, artifacts/*.pkl)
  check  (1) the ZIP unpacked into a temporary folder imports in a clean interpreter and answers False for every problem while
             server_features is not implemented, and False for an unknown model_id;
         (2) with server_features replaced by the feature tables of the 209 training tasks, are_robust gives the answers of
             final-models/final_predictions.csv for every network (the model layer of the submission = the fitted models).
usage: pack41.py pack | check"""
import os, sys, shutil, zipfile, tempfile, subprocess, csv, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FM = os.path.join(ROOT, "experiments", "geometry", "final-models"); SOL = os.path.join(ROOT, "solutions", "geometry-final")
ZIP = os.path.join(ROOT, "dist", "geometry-final.zip")
NETS = ("deepseek", "qwen", "olmo", "skywork")
FILES = ["solution.py", "aimo_final.py", "server_features.py", "small.txt"] + ["artifacts/final_%s.pkl" % t for t in NETS]


def pack():
    os.makedirs(os.path.join(SOL, "artifacts"), exist_ok=True)
    shutil.copy(os.path.join(FM, "aimo_final.py"), os.path.join(SOL, "aimo_final.py"))
    for t in NETS:
        shutil.copy(os.path.join(FM, "final_%s.pkl" % t), os.path.join(SOL, "artifacts", "final_%s.pkl" % t))
    open(os.path.join(SOL, "small.txt"), "w").write("Small Model Track\n")
    os.makedirs(os.path.dirname(ZIP), exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(os.path.join(SOL, f), f)
    print("packed %s: %s (%.0f KB)" % (ZIP, ", ".join(FILES), os.path.getsize(ZIP) / 1024))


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


def check():
    d = tempfile.mkdtemp(prefix="geomfinal_")
    zipfile.ZipFile(ZIP).extractall(d); assert sorted(zipfile.ZipFile(ZIP).namelist()) == sorted(FILES)
    p = subprocess.run([sys.executable, "-I", "-c", PROBE, d], capture_output=True, text=True, cwd=d)
    res = json.loads([l for l in p.stdout.splitlines() if l.startswith("RESULT ")][0][7:])
    ok1 = res == {"deepseek": [False, False], "unknown": [False], "empty": []} and all(type(x) is bool for x in res["deepseek"])
    print("(1) clean import from the ZIP, fallback answers:", res, "->", "OK" if ok1 else "FAIL")
    sys.path.insert(0, d); import solution, server_features
    pred = {}
    for r in csv.DictReader(open(os.path.join(FM, "final_predictions.csv"), encoding="utf-8")):
        pred.setdefault(r["network"], {}).setdefault(r["version"], {})[r["task_id"]] = r["answer_is_robust"] == "True"
    ok2 = True
    for t, (ids, raw) in table_raw().items():
        server_features.extract = lambda net, mid, probs, cols, dl, raw=raw: ({c: raw[c] for c in cols}, [True] * len(probs))
        mid = {v: k for k, v in solution.NETS.items()}[t]; ans = solution.are_robust(mid, "default", ids)
        v = solution._model(t).version; ref = [pred[t][v][i] for i in ids]; same = sum(a == b for a, b in zip(ans, ref))
        ok2 &= same == len(ids)
        print("(2) %-8s %-18s answers equal to final_predictions.csv: %d / %d; answered True %d" % (t, v, same, len(ids), sum(ans)))
    print("check", "OK" if ok1 and ok2 else "FAIL")
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    {"pack": pack, "check": check}[sys.argv[1]]()
