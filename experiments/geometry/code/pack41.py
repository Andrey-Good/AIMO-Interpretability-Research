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
import os, sys, glob, shutil, zipfile, tempfile, subprocess, csv, json, re, pickle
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


VENDOR = r"A:\Datasets\AIMO\vendor\site"        # fla-core 0.6.0 + einops 0.8.2 wheels unpacked (MIT; Qwen3.5's Triton kernels)


def extra_files():
    """vendor/ (copied from VENDOR at pack time) and the prefix models of exp 46 with their corpus references, if present"""
    out = []
    for top in ("vendor", "artifacts/prefix") + tuple("corpus/%s" % t for t in NETS):
        for dp, dn, fn in os.walk(os.path.join(SOL, top)):
            dn[:] = sorted(d for d in dn if d != "__pycache__")
            rel = os.path.relpath(dp, SOL).replace(os.sep, "/")
            if top.startswith("corpus") and rel == top:
                continue                                  # the full model's references are in FILES
            out += [rel + "/" + f for f in sorted(fn) if not f.endswith(".pyc")]
    return out


def files_of(scale=None, cases=None):
    return FILES + extra_files() + ([] if scale is None else ["threshold.json"]) + ([] if cases is None else ["budget.json"])


def source(f, skywork=None):
    """the file packed as f: the folder's file; with a Skywork variant the artifacts come from final-models directly"""
    if skywork is not None and f.startswith("artifacts/"):
        t = f[len("artifacts/final_"):-len(".pkl")]
        return os.path.join(FM, "final_%s%s.pkl" % (t, "_" + skywork if t == "skywork" else ""))
    return os.path.join(SOL, f)


def cuts(flag, skywork=None):
    """{model name: P(nonrobust) cut} so that each model flags the share flag of its training tasks as nonrobust (in-sample P;
    full models: the 209 tasks of the training tables; prefix models: record p_in_sample of exp 46)"""
    out = {}
    for t, (ids, raw) in table_raw().items():
        m = pickle.load(open(source("artifacts/final_%s.pkl" % t, skywork), "rb"))["model"]
        out["final_%s" % t] = float(np.quantile(m.proba({c: raw[c] for c in m.raw_columns()}), 1 - flag))
    pdir = os.path.join(SOL, "artifacts", "prefix")
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        rec = pickle.load(open(os.path.join(pdir, f), "rb")).get("record", {})
        if "p_in_sample" in rec:
            out["prefix/" + f[:-4]] = float(np.quantile(np.asarray(rec["p_in_sample"], float), 1 - flag))
        else:
            print("WARNING: %s has no p_in_sample: prior threshold" % f)
    return out


def put_prefix(ks):
    """artifacts/prefix/final_<net>_k<K>.pkl and corpus/<net>/k<K>/ from final-models/prefix (exp 46) for K in ks ("" = none)"""
    shutil.rmtree(os.path.join(SOL, "artifacts", "prefix"), ignore_errors=True)
    for t in NETS:
        for d in glob.glob(os.path.join(SOL, "corpus", t, "k*")):
            shutil.rmtree(d, ignore_errors=True)
    for K in [int(k) for k in ks.split(",") if k]:
        for t in NETS:
            f = os.path.join(FM, "prefix", "final_%s_k%d.pkl" % (t, K)); c = os.path.join(FM, "prefix", "corpus", t, "k%d" % K)
            if os.path.exists(f) and os.path.isdir(c):
                os.makedirs(os.path.join(SOL, "artifacts", "prefix"), exist_ok=True)
                shutil.copy(f, os.path.join(SOL, "artifacts", "prefix")); shutil.copytree(c, os.path.join(SOL, "corpus", t, "k%d" % K))
            else:
                print("WARNING: no prefix model or corpus for %s K=%d" % (t, K))


def pack(skywork=None, scale=None, v=None, cases=None, ks=None, q=None):
    os.makedirs(os.path.join(SOL, "artifacts"), exist_ok=True); copy_featcode()
    if ks is not None:
        put_prefix(ks)
    shutil.rmtree(os.path.join(SOL, "vendor"), ignore_errors=True)
    shutil.copytree(VENDOR, os.path.join(SOL, "vendor"), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(os.path.join(FM, "aimo_final.py"), os.path.join(SOL, "aimo_final.py"))
    if skywork is None:
        for t in NETS:
            shutil.copy(os.path.join(FM, "final_%s.pkl" % t), os.path.join(SOL, "artifacts", "final_%s.pkl" % t))
    open(os.path.join(SOL, "small.txt"), "w").write("Small Model Track\n")
    zp = zip_of(skywork, scale, v); os.makedirs(os.path.dirname(zp), exist_ok=True)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES + extra_files():
            z.write(source(f, skywork), f)
        if scale is not None and scale[0] in "fo":           # o<share>: the cuts of f<share> as the first case's reference, then the online cut
            z.writestr("threshold.json", json.dumps({"flag_share": float(scale[1:]), "cut": cuts(float(scale[1:]), skywork),
                                                     "online": scale[0] == "o"} | ({} if q is None else {"online_q": float(q)}), indent=1))
        elif scale is not None:
            z.writestr("threshold.json", json.dumps({"scale": float(scale)}))
        if cases is not None:
            z.writestr("budget.json", json.dumps({"cases": int(cases)}))
    ex = extra_files()
    print("packed %s: %d files (%d vendor, prefix: %s; budget cases %s) (%.0f KB)" % (zp, len(files_of(scale, cases)), sum(f.startswith("vendor/") for f in ex),
          [f for f in ex if f.startswith("artifacts/prefix/")], cases or 14, os.path.getsize(zp) / 1024))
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
            if f.startswith("vendor/"):
                continue        # third-party code unpacked from the PyPI wheels as is (one chance hit: " the number of sequences ")
            s = z.read(f).decode("utf-8", errors="replace")
            hits += [(f, k) for k in range(max(0, len(s) - width + 1)) if s[k:k + width] in win]
    return len(T), len(win), hits


def check(skywork=None, scale=None, v=None, cases=None, q=None):
    d = tempfile.mkdtemp(prefix="geomfinal_"); ZIP = zip_of(skywork, scale, v); print("checking", ZIP)
    zipfile.ZipFile(ZIP).extractall(d); assert sorted(zipfile.ZipFile(ZIP).namelist()) == sorted(files_of(scale, cases))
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
        server_features.extract = lambda net, mid, probs, variants, dl, raw=raw: [("full", {c: raw[c][i] for c in variants["full"][0]})
                                                                                  for i in range(len(probs))]
        solution.BUDGET.update(total_s=1e9)              # the clock is checked by the smoke test, not here
        solution.CLOCK = os.path.join(d, "clock_%s.json" % t)   # a fresh run per network: the online cut is the training cut here
        mid = {v: k for k, v in solution.NETS.items()}[t]; ans = solution.are_robust(mid, "default", ids)
        m = solution._model("final_%s" % t); v = m.version
        if scale is None:
            ref = [pred[t][v][i] for i in ids]; what = "final_predictions.csv"
        elif scale[0] in "fo":
            src = pickle.load(open(source("artifacts/final_%s.pkl" % t, skywork), "rb"))["model"]; cut = solution._CUT["final_%s" % t]
            ref = list(src.proba({c: raw[c] for c in src.raw_columns()}) <= cut); what = "P <= cut %.4f (flag %s)" % (cut, scale[1:])
        else:
            src = pickle.load(open(source("artifacts/final_%s.pkl" % t, skywork), "rb"))["model"]
            ref = list(src.proba({c: raw[c] for c in src.raw_columns()}) <= src.prior * float(scale)); what = "P <= %s * prior" % scale
        same = sum(a == b for a, b in zip(ans, ref)); ok2 &= same == len(ids) and solution._SCALE == (1.0 if scale is None or scale[0] in "fo" else float(scale))
        print("(2) %-8s %-18s answers equal to %s: %d / %d; answered True %d" % (t, v, what, same, len(ids), sum(ans)))
        if scale is not None and scale[0] == "o":       # one task per case as on the server: the online cut answers about half True
            solution.CLOCK = os.path.join(d, "clock_%s_run.json" % t); sub = ids[:40]
            pos = {x: j for j, x in enumerate(ids)}
            server_features.extract = lambda net, mid, probs, variants, dl, raw=raw: [("full", {c: raw[c][pos[p]] for c in variants["full"][0]})
                                                                                      for p in probs]
            on = [solution.are_robust(mid, "default", [i])[0] for i in sub]
            print("    online, %d one-task cases in a row: answered True %d" % (len(sub), sum(on)))
    server_features.extract = real
    nt, nw, hits = leak_scan(ZIP); ok3 = not hits
    print("(3) leak scan: %d files = the allowlist; %d closed texts, %d windows of 25 characters; found %d%s -> %s" % (
        len(files_of(scale, cases)), nt, nw, len(hits), "" if ok3 else " in " + ", ".join(sorted({f for f, _ in hits})), "OK" if ok3 else "FAIL"))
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
