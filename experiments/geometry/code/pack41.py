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
  scale=c<share>  v8: as o<share> plus "combine": true (our online score + the teammate's perturbation score, tm/); the CPU check stubs his score (nan, then synthetic).
  v=<n>  a version suffix -v<n> of the ZIP name (v=2: the server code with the deadline-bounded steps of 01.11, evening).
  packfast / checkfast  v10-fast (solutions/geometry-fast): the teammate's score on 2048 tokens only -> dist/geometry-final-xfast-v10.zip
usage: pack41.py pack [skywork=<tag>] [scale=<s>] [v=<n>] | check [skywork=<tag>] [scale=<s>] [v=<n>] | probe"""
import os, sys, glob, shutil, zipfile, tempfile, subprocess, csv, json, re, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FM = os.path.join(ROOT, "experiments", "geometry", "final-models"); SOL = os.path.join(ROOT, "solutions", "geometry-final")
ZIP = os.path.join(ROOT, "dist", "geometry-final.zip")
TEXTS = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "texts.json")
NETS = ("deepseek", "qwen", "olmo", "skywork")
FEATCODE = ["build_table.py", "new_feats04.py", "shape05.py", "text_units07.py", "feats08.py", "feats10.py", "junk12.py", "mathop12.py",
            "answer13.py", "clusters14.py", "static14.py", "graph14.py", "split16.py", "noopwidth16.py", "features.py", "text32.py",
            "main_model.py", "lastlayer/extra19.py", "lastlayer/to_geom.py"]
CORPUS = {"deepseek": ["stats.npz", "types6.npy"]}
CORPUS.update({t: ["stats.npz", "types6.npy", "calib.json", "axes.npz", "km.npz", "columns.json"] for t in ("olmo", "skywork", "qwen")})
FILES = (["solution.py", "aimo_final.py", "server_features.py", "featpipe.py", "olmo_prompt.json", "small.txt"] + ["artifacts/final_%s.pkl" % t for t in NETS]
         + ["tm/__init__.py", "tm/head.py", "tm/transport.py", "artifacts/tm_head.json"]       # the teammate's perturbation rules and constants (v8)
         + ["tm2048.py", "artifacts/tm2048_norm.json"]             # v9: his score on the first 2048 tokens of our trace and its per-network standardization
         + ["featcode/" + os.path.basename(f) for f in FEATCODE] + ["corpus/%s/%s" % (t, f) for t in NETS for f in CORPUS[t]])


PERT = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "%s-pert", "pert47.csv")


def pert_tm2048(t, k=2048):
    """{task id: p47_tm_k<k>} of the exp 47 table of network t (finite values only)"""
    out = {}
    for r in csv.DictReader(open(PERT % t, encoding="utf-8")):
        try:
            v = float(r["p47_tm_k%d" % k])
        except ValueError:
            continue
        if np.isfinite(v):
            out[r["task_id"]] = v
    return out


def write_tm_norm(k=2048):
    """artifacts/tm<k>_norm.json: mean and sd (ddof 0) of p47_tm_k<k> over the network's training tasks of the exp 47 table"""
    norm = {t: {"mean": float(np.mean(list(v.values()))), "sd": float(np.std(list(v.values()))), "n": len(v)} for t in NETS for v in [pert_tm2048(t, k)]}
    json.dump(norm | {"source": "exp 47 pert47.csv, column p47_tm_k%d (higher = more robust)" % k}, open(os.path.join(SOL, "artifacts", "tm%d_norm.json" % k), "w"), indent=1)
    return norm


def copy_featcode():
    os.makedirs(os.path.join(SOL, "featcode"), exist_ok=True)
    for f in FEATCODE:
        shutil.copy(os.path.join(HERE, f), os.path.join(SOL, "featcode", os.path.basename(f)))


def zip_of(skywork=None, scale=None, v=None):          # scale "t2048": v9, the teammate's score on 2048 tokens combined with the prefix model (flag share .45)
    if skywork is None and scale is None and v is None:
        return ZIP
    return os.path.join(ROOT, "dist", "geometry-final%s%s%s.zip" % ("" if skywork is None else "-" + skywork, "" if scale is None else "-x" + scale,
                                                                   "" if v is None else "-v" + v))


VENDOR = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "vendor", "site")        # fla-core 0.6.0 + einops 0.8.2 wheels unpacked (MIT; Qwen3.5's Triton kernels)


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


def prefix_map(ks):
    """ks "qwen:12288,skywork:12288,olmo:8192,deepseek:8192" -> {net: K} (v8: prefix models only, no full-trace model); a plain list -> None"""
    return {a.split(":")[0]: int(a.split(":")[1]) for a in ks.split(",")} if ks and ":" in ks else None


def base_files(pk=None):
    """FILES; with a prefix map without the full-trace models and their corpus references"""
    return [f for f in FILES if not (pk and (f.startswith("artifacts/final_") or (f.startswith("corpus/") and f.count("/") == 2)))]


def files_of(scale=None, cases=None, pk=None):
    return base_files(pk) + extra_files() + ([] if scale is None else ["threshold.json"]) + ([] if cases is None else ["budget.json"])


def source(f, skywork=None):
    """the file packed as f: the folder's file; with a Skywork variant the artifacts come from final-models directly"""
    if skywork is not None and f.startswith("artifacts/final_"):
        t = f[len("artifacts/final_"):-len(".pkl")]
        return os.path.join(FM, "final_%s%s.pkl" % (t, "_" + skywork if t == "skywork" else ""))
    return os.path.join(SOL, f)


def cuts(flag, skywork=None, pk=None):
    """{model name: P(nonrobust) cut} so that each model flags the share flag of its training tasks as nonrobust (in-sample P;
    full models: the 209 tasks of the training tables; prefix models: record p_in_sample of exp 46)"""
    out = {}; sys.path.insert(0, FM)       # aimo_final for the pickles
    for t, (ids, raw) in ({} if pk else table_raw()).items():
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
    pk = prefix_map(ks)
    for K, t in [(K, t) for K in ([] if pk else [int(k) for k in ks.split(",") if k]) for t in NETS] + [(K, t) for t, K in (pk or {}).items()]:
        if True:
            f = os.path.join(FM, "prefix", "final_%s_k%d.pkl" % (t, K)); c = os.path.join(FM, "prefix", "corpus", t, "k%d" % K)
            if os.path.exists(f) and os.path.isdir(c):
                os.makedirs(os.path.join(SOL, "artifacts", "prefix"), exist_ok=True)
                shutil.copy(f, os.path.join(SOL, "artifacts", "prefix")); shutil.copytree(c, os.path.join(SOL, "corpus", t, "k%d" % K))
            else:
                print("WARNING: no prefix model or corpus for %s K=%d" % (t, K))


def pack(skywork=None, scale=None, v=None, cases=None, ks=None, q=None):
    pk = prefix_map(ks)
    os.makedirs(os.path.join(SOL, "artifacts"), exist_ok=True); copy_featcode(); write_tm_norm()
    tmk = int(scale[1:]) if scale and scale[0] == "t" else 0; flag = 0.45 if tmk else None
    if ks is not None:
        put_prefix(ks)
    shutil.rmtree(os.path.join(SOL, "vendor"), ignore_errors=True)
    shutil.copytree(VENDOR, os.path.join(SOL, "vendor"), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(os.path.join(FM, "aimo_final.py"), os.path.join(SOL, "aimo_final.py"))
    if skywork is None and not pk:
        for t in NETS:
            shutil.copy(os.path.join(FM, "final_%s.pkl" % t), os.path.join(SOL, "artifacts", "final_%s.pkl" % t))
    open(os.path.join(SOL, "small.txt"), "w").write("Small Model Track\n")
    zp = zip_of(skywork, scale, v); os.makedirs(os.path.dirname(zp), exist_ok=True)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in base_files(pk) + extra_files():
            z.write(source(f, skywork), f)
        if scale is not None and scale[0] in "foct":          # o<share>: the cuts of f<share> as the first case's reference, then the online cut
            # c<share>: as o<share> plus "combine": true (v8: our online score combined with the teammate's perturbation score)
            fs = flag or float(scale[1:])
            z.writestr("threshold.json", json.dumps({"flag_share": fs, "cut": cuts(fs, skywork, pk),
                                                     "online": scale[0] in "oct"} | ({"combine": True} if scale[0] in "ct" else {})
                                                    | ({"tm_k": tmk} if tmk else {}) | ({"prefix_k": pk} if pk else {})
                                                    | ({} if q is None else {"online_q": float(q)}), indent=1))
        elif scale is not None:
            z.writestr("threshold.json", json.dumps({"scale": float(scale)}))
        if cases is not None:
            z.writestr("budget.json", json.dumps({"cases": int(cases)}))
    ex = extra_files()
    print("packed %s: %d files (%d vendor, prefix: %s; budget cases %s) (%.0f KB)" % (zp, len(files_of(scale, cases, pk)), sum(f.startswith("vendor/") for f in ex),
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


def check_prefix(ZIP, d, pk, scale, cases, ok1, solution, server_features):
    """check (2) and (4) for prefix-only submissions: the tables of the full-trace models do not apply to the cut traces, so the raw columns
    are drawn from the training reference values stored in each prefix model's inputs (independently per column, seed 0); are_robust must
    equal P <= the packed cut for every network; no full-trace model may be loaded"""
    ok2 = True; rng = np.random.default_rng(0); nan = float("nan"); real = server_features.extract; samples = {}
    assert solution._PK == pk and not any(os.path.exists(os.path.join(d, "artifacts", "final_%s.pkl" % t)) for t in NETS)
    for t in NETS:
        names = solution._variants(t); assert list(names) == [pk[t]], names
        m = solution._model(names[pk[t]]); ref = {}
        for inp in m.core.inputs.values():
            for c, r in zip(inp.cols, inp.ref):
                ref.setdefault(c, r)
        n = 200; raw = {c: ref[c][rng.integers(0, len(ref[c]), n)] for c in m.raw_columns()}; samples[t] = raw
        server_features.extract = lambda net, mid, probs, variants, dl, tm_k=0, raw=raw, K=pk[t]: [(K, {c: raw[c][int(p)] for c in variants[K][0]}) for p in probs]
        solution.BUDGET.update(total_s=1e9); solution.CLOCK = os.path.join(d, "clock_%s.json" % t)
        mid = {v: k for k, v in solution.NETS.items()}[t]; cut = solution._CUT[names[pk[t]]]
        ans = solution.are_robust(mid, "default", [str(i) for i in range(n)])
        want = list(m.proba(raw) <= cut); same = sum(a == b for a, b in zip(ans, want)); ok2 &= same == n and solution._COMBINE == (scale[0] in "ct")
        print("(2) %-8s prefix K=%-5d %-12s answers equal to P <= cut %.4f: %d / %d; answered True %d; z mean %.2f sd %.2f" % (
            t, pk[t], m.version, cut, same, n, sum(ans), m.z(raw).mean(), m.z(raw).std()))
        solution.CLOCK = os.path.join(d, "clock_%s_run.json" % t)
        on = [solution.are_robust(mid, "default", [str(i)])[0] for i in range(40)]
        print("    online, 40 one-task cases in a row: answered True %d" % sum(on))
    server_features.extract = real
    ok4 = check_tm2048(solution, server_features, d, pk) if scale[0] == "t" else True
    nt, nw, hits = leak_scan(ZIP); ok3 = not hits
    print("(3) leak scan: %d files = the allowlist; %d closed texts, %d windows of 25 characters; found %d%s -> %s" % (
        len(files_of(scale, cases, pk)), nt, nw, len(hits), "" if ok3 else " in " + ", ".join(sorted({f for f, _ in hits})), "OK" if ok3 else "FAIL"))
    print("check", "OK" if ok1 and ok2 and ok3 and ok4 else "FAIL")
    shutil.rmtree(d, ignore_errors=True)


def check_tm2048(solution, server_features, d, pk):
    """(4) v9: the decision rule on synthetic numbers, the standardization file, then are_robust end to end on the stored training values:
    for each network the tasks with a p47_tm_k2048 and a prefix-model P (record p_in_sample, K = pk) are served one after the other as one-task
    cases of a fresh run; the stub of server_features.extract returns the stored raw tm (and dummy features), solution._u returns the u stored
    for the task (u = sign(b) (logit P - a) / b, the inverse of the calibration); the answers must equal an independent re-implementation of
    c = .5 (-tm_z) + .5 u <= the median of the network's earlier c (0 for the first case; with one earlier case the mean of it and the median of
    all). The fallbacks (tm missing, features missing) are served from the same tasks"""
    nan = float("nan"); ok = True; sig = lambda p: float(np.log(p / (1 - p)))
    rules = [((1.0, 0.0, 0.0, 0.0), True), ((-1.0, 0.0, 0.0, 0.0), False), ((0.0, 0.0, 0.0, 0.0), True), ((0.0, 1.0, 0.0, 0.0), False),
             ((0.0, -1.0, 0.0, 0.0), True), ((1.0, 0.9, 0.0, 0.0), True), ((-1.0, -0.9, 0.0, 0.0), False), ((0.5, 1.5, 0.0, 0.0), False),
             ((2.0, 1.5, 0.0, 0.0), True), ((1.0, 0.0, -0.6, 0.0), False), ((1.0, 0.0, -0.4, 0.0), True),           # ref_c shifts the cut
             ((nan, 0.3, 9.0, 0.5), True), ((nan, 0.7, 9.0, 0.5), False), ((float("inf"), 0.7, 9.0, 0.5), False),   # tm missing: u <= ref_u
             ((0.4, nan, 9.0, 9.0), True), ((0.0, None, 9.0, 9.0), True), ((-0.4, nan, 9.0, 9.0), False), ((nan, nan, 0.0, 0.0), None)]
    bad = [(a, want, solution.decide(*a)[0]) for a, want in rules if solution.decide(*a)[0] is not want]
    print("(4) decide(): %d synthetic cases, wrong %d %s" % (len(rules), len(bad), bad)); ok &= not bad
    norm = json.load(open(os.path.join(d, "artifacts", "tm2048_norm.json")))
    for t in NETS:
        v = np.array(list(pert_tm2048(t).values())); okn = abs(norm[t]["mean"] - v.mean()) < 1e-9 and abs(norm[t]["sd"] - v.std()) < 1e-9 and norm[t]["n"] == len(v)
        z = np.array([solution.tm_standardized(t, x) for x in v]); okn &= abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-9
        ok &= okn; print("    tm2048_norm %-8s mean %.3f sd %.3f n %d: standardized mean %.1e sd %.4f -> %s" % (t, norm[t]["mean"], norm[t]["sd"], norm[t]["n"], z.mean(), z.std(), "OK" if okn else "FAIL"))
    ok &= solution.tm_standardized("qwen", nan) != solution.tm_standardized("qwen", nan) and solution.tm_standardized("nope", 1.0) != solution.tm_standardized("nope", 1.0)
    real_ex, real_u = server_features.extract, solution._u; solution.BUDGET.update(total_s=1e9)
    for t in NETS:
        mid = {v: k for k, v in solution.NETS.items()}[t]; name = solution._variants(t)[pk[t]]; m = solution._model(name)
        rec = pickle.load(open(os.path.join(d, "artifacts", name + ".pkl"), "rb"))["record"]; P = dict(zip(rec["p_in_sample_task_ids"], rec["p_in_sample"]))
        tm = pert_tm2048(t); ids = [i for i in P if i in tm]; a, b = m.calib; s = 1.0 if b >= 0 else -1.0
        U = np.array([s * (sig(min(max(P[i], 1e-9), 1 - 1e-9)) - a) / b for i in ids]); TMZ = np.array([solution.tm_standardized(t, tm[i]) for i in ids])
        C = 0.5 * (-TMZ) + 0.5 * U; u0 = s * (sig(solution._CUT[name]) - a) / b
        cur = {}; cols = m.raw_columns()
        server_features.extract = lambda net, mid_, probs, variants, dl, tm_k=0: [(pk[t], {c: float(probs[0]) for c in variants[pk[t]][0]} | cur) for _ in probs]
        solution._u = lambda mm, raw, cut: (U[int(raw[cols[0]][0])], u0)
        modes = {"both": (True, True), "tm missing": (False, True), "features missing": (True, False)}
        for mode, (has_tm, has_u) in modes.items():
            solution.CLOCK = os.path.join(d, "clock_%s_%s.json" % (t, mode.replace(" ", "_")))
            ans = []; hc = []; hu = []
            for j in range(len(ids)):
                cur.clear(); cur["_tm2048"] = tm[ids[j]] if has_tm else nan
                if has_u:
                    server_features.extract = lambda net, mid_, probs, variants, dl, tm_k=0, j=j: [(pk[t], {c: float(j) for c in variants[pk[t]][0]} | cur)]
                else:
                    server_features.extract = lambda net, mid_, probs, variants, dl, tm_k=0: [(None, dict(cur))]
                ans.append(solution.are_robust(mid, "default", [str(j)])[0])
            want = []
            for j in range(len(ids)):                            # independent re-implementation of the online rule (q = .5)
                ref = lambda own, v0: float(np.median(own)) if len(own) >= 2 else (own[0] + float(np.median(own))) / 2 if own else v0
                if has_tm and has_u:
                    want.append(bool(C[j] <= ref(hc, 0.0))); hc.append(C[j]); hu.append(U[j])
                elif has_u:
                    want.append(bool(U[j] <= ref(hu, u0))); hu.append(U[j])
                else:
                    want.append(bool(TMZ[j] >= 0))
            same = sum(x == y for x, y in zip(ans, want)); ok &= same == len(ids)
            print("    %-8s K=%-5d %-17s %3d tasks: answers equal to the rule %d / %d; answered True %d" % (t, pk[t], mode, len(ids), same, len(ids), sum(ans)))
        print("      training c: median %.2f, share c <= 0 %.2f; u mean %.2f sd %.2f; tm_z mean %.2f" % (np.median(C), (C <= 0).mean(), U.mean(), U.std(), TMZ.mean()))
    server_features.extract, solution._u = real_ex, real_u
    # time: the worst case of the public mix (qwen 5, skywork 3, olmo 3, deepseek 3) at the server speeds, every case generating its K tokens
    speed = {"qwen": 67, "skywork": 74, "olmo": 47, "deepseek": 61}; mix = {"qwen": 5, "skywork": 3, "olmo": 3, "deepseek": 3}
    est = {t: pk[t] / speed[t] + 60 + server_features.TM_S for t in NETS}; cap = {t: solution.SHARE[t] for t in NETS}
    print("    time: per case at the server speeds (K tokens + 60 s load/features + %.0f s score): %s; shares %s; public mix 14 cases: expected %.0f s, "
          "every share used %.0f s (14 x 10 s overhead included) vs the 4200 s limit" % (server_features.TM_S, {t: round(v) for t, v in est.items()}, cap,
          sum(mix[t] * est[t] for t in NETS) + 140, sum(mix[t] * cap[t] for t in NETS) + 140))
    return ok


def check(skywork=None, scale=None, v=None, cases=None, q=None, ks=None):
    pk = prefix_map(ks)
    d = tempfile.mkdtemp(prefix="geomfinal_"); ZIP = zip_of(skywork, scale, v); print("checking", ZIP)
    zipfile.ZipFile(ZIP).extractall(d); assert sorted(zipfile.ZipFile(ZIP).namelist()) == sorted(files_of(scale, cases, pk))
    p = subprocess.run([sys.executable, "-I", "-c", PROBE, d], capture_output=True, text=True, cwd=d)
    res = json.loads([l for l in p.stdout.splitlines() if l.startswith("RESULT ")][0][7:])
    ok1 = res["unknown"] == [False] and res["empty"] == [] and len(res["deepseek"]) == 2 and all(type(x) is bool for x in res["deepseek"])
    print("(1) clean import from the ZIP (no GPU model here: the feature step fails and answers False):", res, "->", "OK" if ok1 else "FAIL")
    sys.path.insert(0, d); import solution, server_features
    if pk:
        return check_prefix(ZIP, d, pk, scale, cases, ok1, solution, server_features)
    pred = {}
    for r in csv.DictReader(open(os.path.join(FM, "final_predictions.csv"), encoding="utf-8")):
        pred.setdefault(r["network"], {}).setdefault(r["version"], {})[r["task_id"]] = r["answer_is_robust"] == "True"
    ok2 = True
    real = server_features.extract
    for t, (ids, raw) in table_raw().items():
        server_features.extract = lambda net, mid, probs, variants, dl, tm_k=0, raw=raw: [("full", {c: raw[c][i] for c in variants["full"][0]})
                                                                                  for i in range(len(probs))]
        solution.BUDGET.update(total_s=1e9)              # the clock is checked by the smoke test, not here
        solution.CLOCK = os.path.join(d, "clock_%s.json" % t)   # a fresh run per network: the online cut is the training cut here
        mid = {v: k for k, v in solution.NETS.items()}[t]; ans = solution.are_robust(mid, "default", ids)
        m = solution._model("final_%s" % t); v = m.version
        if scale is None:
            ref = [pred[t][v][i] for i in ids]; what = "final_predictions.csv"
        elif scale[0] in "foc":
            src = pickle.load(open(source("artifacts/final_%s.pkl" % t, skywork), "rb"))["model"]; cut = solution._CUT["final_%s" % t]
            ref = list(src.proba({c: raw[c] for c in src.raw_columns()}) <= cut); what = "P <= cut %.4f (flag %s)" % (cut, scale[1:])
        else:
            src = pickle.load(open(source("artifacts/final_%s.pkl" % t, skywork), "rb"))["model"]
            ref = list(src.proba({c: raw[c] for c in src.raw_columns()}) <= src.prior * float(scale)); what = "P <= %s * prior" % scale
        same = sum(a == b for a, b in zip(ans, ref)); ok2 &= same == len(ids) and solution._SCALE == (1.0 if scale is None or scale[0] in "foc" else float(scale))
        print("(2) %-8s %-18s answers equal to %s: %d / %d; answered True %d" % (t, v, what, same, len(ids), sum(ans)))
        if scale is not None and scale[0] in "oc":       # one task per case as on the server: the online cut answers about half True
            solution.CLOCK = os.path.join(d, "clock_%s_run.json" % t); sub = ids[:40]
            pos = {x: j for j, x in enumerate(ids)}
            server_features.extract = lambda net, mid, probs, variants, dl, tm_k=0, raw=raw: [("full", {c: raw[c][pos[p]] for c in variants["full"][0]})
                                                                                      for p in probs]
            on = [solution.are_robust(mid, "default", [i])[0] for i in sub]
            print("    online, %d one-task cases in a row: answered True %d" % (len(sub), sum(on)))
    server_features.extract = real
    ok4 = True
    nt, nw, hits = leak_scan(ZIP); ok3 = not hits
    print("(3) leak scan: %d files = the allowlist; %d closed texts, %d windows of 25 characters; found %d%s -> %s" % (
        len(files_of(scale, cases, pk)), nt, nw, len(hits), "" if ok3 else " in " + ", ".join(sorted({f for f, _ in hits})), "OK" if ok3 else "FAIL"))
    print("check", "OK" if ok1 and ok2 and ok3 and ok4 else "FAIL")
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


# ---- v10-fast: the teammate's score on the first 2048 tokens of our own trace, nothing else (solutions/geometry-fast) ----
FAST = os.path.join(ROOT, "solutions", "geometry-fast"); FAST_ZIP = os.path.join(ROOT, "dist", "geometry-final-xfast-v10.zip"); FAST512_ZIP = os.path.join(ROOT, "dist", "geometry-final-xfast512-v12.zip"); FAST13_ZIP = os.path.join(ROOT, "dist", "geometry-final-xfast512fix-v13.zip"); FAST14_ZIP = os.path.join(ROOT, "dist", "geometry-final-xgreedy512-v14.zip")
FAST_SRC = {"solution.py": FAST, "server_features.py": FAST}          # the rest comes from solutions/geometry-final (v9 files as they are)
FAST_FILES = (["solution.py", "server_features.py", "tm2048.py", "olmo_prompt.json", "small.txt", "tm/__init__.py", "tm/head.py", "tm/transport.py",
               "artifacts/tm_head.json"])


def fast_files(k):
    return FAST_FILES + ["artifacts/tm%d_norm.json" % k] + ([] if k == 2048 else ["fast_k.json"])


def fast_vendor():
    out = []
    for dp, dn, fn in os.walk(VENDOR):
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        out += ["vendor/" + os.path.relpath(os.path.join(dp, f), VENDOR).replace(os.sep, "/") for f in sorted(fn) if not f.endswith(".pyc")]
    return out


def pack_fast(k="2048", rule=None, greedy=None):
    k = int(k); zp = FAST14_ZIP if greedy else FAST13_ZIP if rule == "raw" else FAST_ZIP if k == 2048 else FAST512_ZIP; write_tm_norm(k); open(os.path.join(SOL, "small.txt"), "w").write("Small Model Track\n")
    os.makedirs(os.path.dirname(zp), exist_ok=True)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in fast_files(k):
            if f == "fast_k.json":
                z.writestr(f, json.dumps({"k": k} | ({"rule": "raw"} if rule == "raw" else {}) | ({"greedy": True} if greedy else {})))
            else:
                z.write(os.path.join(FAST_SRC.get(f, SOL), f), f)
        for f in fast_vendor():
            z.write(os.path.join(VENDOR, f[len("vendor/"):]), f)
    print("packed %s: %d files (%d vendor) (%.0f KB)" % (zp, len(fast_files(k)) + len(fast_vendor()), len(fast_vendor()), os.path.getsize(zp) / 1024))


FAST_PROBE = r"""
import sys, json
sys.path.insert(0, sys.argv[1]); import solution
heavy = sorted(m for m in ("torch", "numpy", "transformers", "featpipe", "pickle", "aimo_final", "tokenizers", "server_features") if m in sys.modules)
r = {"deepseek": solution.are_robust("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default", ["p1", "p2"]),
     "unknown": solution.are_robust("someone/else", "default", ["p1"]), "empty": solution.are_robust("Qwen/Qwen3.5-4B", "low", []), "heavy_at_import": heavy}
print("RESULT " + json.dumps(r))
"""


def check_fast(k="2048", rule=None, greedy=None):
    k = int(k); FZ = FAST14_ZIP if greedy else FAST13_ZIP if rule == "raw" else FAST_ZIP if k == 2048 else FAST512_ZIP
    d = tempfile.mkdtemp(prefix="geomfast_"); print("checking", FZ)
    zipfile.ZipFile(FZ).extractall(d)
    ok = sorted(zipfile.ZipFile(FZ).namelist()) == sorted(fast_files(k) + fast_vendor())
    env = dict(os.environ, HOME=d, USERPROFILE=d); env.pop("HF_HOME", None)
    p = subprocess.run([sys.executable, "-I", "-c", FAST_PROBE, d], capture_output=True, text=True, cwd=d, env=env)
    res = json.loads([l for l in p.stdout.splitlines() if l.startswith("RESULT ")][0][7:])
    ok1 = res["unknown"] == [True] and res["empty"] == [] and res["deepseek"] == [True, True] and res["heavy_at_import"] == []
    print("(1) clean import from the ZIP (-I, no weights: tm missing -> True); heavy modules loaded by the import alone: %s; %s -> %s" % (
        res["heavy_at_import"] or "none", {k: v for k, v in res.items() if k != "heavy_at_import"}, "OK" if ok1 else "FAIL"))
    ok &= ok1
    sys.path.insert(0, d); sys.modules.pop("solution", None); sys.modules.pop("server_features", None)
    import solution, server_features
    ok &= solution._K == k and server_features.K == k; print("    K in solution / server_features: %d / %d" % (solution._K, server_features.K))
    nan = float("nan")
    if rule == "raw":                                  # v13: his rule on the raw score, no history
        ok &= solution.RAW_RULE and solution.METHOD == ("geometry-fast-14" if greedy else "geometry-fast-13") and server_features.METHOD == solution.METHOD and server_features.GREEDY == bool(greedy) and solution.THRESHOLD == 0.0
        rr = [(0.5, True), (1e-9, True), (0.0, False), (-1e-9, False), (-2.0, False), (nan, True), (None, True), (float("inf"), True), (float("-inf"), True)]
        bad = [(x, w, solution.decide_raw(x)) for x, w in rr if solution.decide_raw(x) is not w]
        print("(2r) decide_raw(): raw > 0 -> True, = 0 -> False, nan/None/inf -> True: %d cases, wrong %d %s; method %s, threshold %s" % (len(rr), len(bad), bad, solution.METHOD, solution.THRESHOLD)); ok &= not bad
    rules = [((1.0, []), True), ((-1.0, []), False), ((0.0, []), True), ((nan, []), True), ((None, []), True), ((float("inf"), []), True),
             ((0.5, [0.2]), True), ((0.1, [0.2]), False), ((0.2, [0.2]), True), ((-0.3, [-1.0, 0.5, 0.4]), False), ((0.4, [-1.0, 0.5, 0.4]), True),
             ((0.39, [-1.0, 0.5, 0.4]), False), ((0.5, [-1.0, 0.5, 0.4]), True), ((0.2, [0.1, 0.3]), True), ((0.19, [0.1, 0.3]), False), ((nan, [0.3]), True)]
    bad = [(a, want, solution.decide(*a)[0]) for a, want in rules if solution.decide(*a)[0] is not want]
    print("(2) decide(): %d synthetic cases (median reference, ties robust, tm missing True), wrong %d %s" % (len(rules), len(bad), bad)); ok &= not bad
    norm = json.load(open(os.path.join(d, "artifacts", "tm%d_norm.json" % k)))
    for t in NETS:
        v = np.array(list(pert_tm2048(t, k).values())); z = np.array([solution.tm_standardized(t, x) for x in v])
        okn = abs(norm[t]["mean"] - v.mean()) < 1e-9 and abs(z.mean()) < 1e-9 and abs(z.std() - 1) < 1e-9; ok &= okn
        print("    tm2048_norm %-8s mean %.3f sd %.3f n %d: standardized mean %.1e sd %.4f -> %s" % (t, norm[t]["mean"], norm[t]["sd"], norm[t]["n"], z.mean(), z.std(), "OK" if okn else "FAIL"))
    ok &= solution.tm_standardized("qwen", nan) != solution.tm_standardized("qwen", nan) and solution.tm_standardized("nope", 1.0) != solution.tm_standardized("nope", 1.0)
    # end to end: the stored raw tm of the training tasks, served as one-task cases of a fresh run (server_features.extract stubbed), against an independent rule
    real = server_features.extract; solution.TOTAL_S = 1e9; share = {}
    for t in NETS:
        mid = {v: k for k, v in solution.NETS.items()}[t]; tm = pert_tm2048(t, k); ids = sorted(tm); cur = {}
        server_features.extract = lambda net, m, probs, dl: [(cur["tm"], {"tokens": k}) for _ in probs]
        solution.CLOCK = os.path.join(d, "clock_%s.json" % t); ans = []
        for i in ids:
            cur["tm"] = tm[i]; ans.append(solution.are_robust(mid, "default", [i])[0])
        Z = [solution.tm_standardized(t, tm[i]) for i in ids]; want = []; hist = []
        for z in Z:
            ref = float(np.median(hist)) if hist else 0.0; want.append(bool(z >= ref)); hist.append(z)
        if rule == "raw":
            want = [bool(tm[i] > 0) for i in ids]
        same = sum(a == b for a, b in zip(ans, want)); ok &= same == len(ids); share[t] = sum(ans) / len(ans)
        if rule == "raw":
            ok &= not json.load(open(solution.CLOCK)).get("tm")        # no history kept
        server_features.extract = lambda net, m, probs, dl: [(nan, {}) for _ in probs]          # tm missing for every case -> True
        solution.CLOCK = os.path.join(d, "clock_%s_nan.json" % t); fb = [solution.are_robust(mid, "default", [i])[0] for i in ids[:20]]
        server_features.extract = lambda net, m, probs, dl: (_ for _ in ()).throw(RuntimeError("boom"))   # an exception -> True
        solution.CLOCK = os.path.join(d, "clock_%s_err.json" % t); er = [solution.are_robust(mid, "default", [i])[0] for i in ids[:5]]
        ok &= all(fb) and all(er)
        print("(3) %-8s %3d one-task cases in a row: answers equal to the rule %d / %d; answered True %.2f; tm missing -> all True %s; extract error -> all True %s" % (
            t, len(ids), same, len(ids), share[t], all(fb), all(er)))
    solution.TOTAL_S = 100.0; solution.CLOCK = os.path.join(d, "clock_time.json")           # out of time: answers True at once, no model
    server_features.extract = lambda *a: (_ for _ in ()).throw(AssertionError("must not run"))
    okt = solution.are_robust("Qwen/Qwen3.5-4B", "default", ["x"]) == [True]; ok &= okt; print("    out of time (TOTAL_S 100 s): True at once, no extract -> %s" % okt)
    server_features.extract = real
    # time at the server speeds: tokens / speed + load (5 s after the first case) + the score + the fla check for qwen; ~10 s of process start per case
    speed = {"qwen": 67, "skywork": 74, "olmo": 47, "deepseek": 61}; mix = {"qwen": 5, "skywork": 3, "olmo": 3, "deepseek": 3}
    for tm_s in ((8.0, 15.0) if k == 2048 else (2.0, 4.0)):
        est = {t: k / speed[t] + 5 + tm_s + (4 if t == "qwen" else 0) + 10 for t in NETS}
        print("    time, score %.0f s: per case incl. 10 s start %s; public mix 14 cases %.0f s (+ ~40 s cold first load) vs v9 ~3460 s, limit 4200 s" % (
            tm_s, {t: round(v) for t, v in est.items()}, sum(mix[t] * est[t] for t in NETS)))
    nt, nw, hits = leak_scan(FZ); ok3 = not hits
    print("(4) leak scan: %d files; %d closed texts, %d windows of 25 characters; found %d%s -> %s" % (
        len(fast_files(k)) + len(fast_vendor()), nt, nw, len(hits), "" if ok3 else " in " + ", ".join(sorted({f for f, _ in hits})), "OK" if ok3 else "FAIL"))
    print("check", "OK" if ok and ok3 else "FAIL")
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    {"pack": pack, "check": check, "featcode": copy_featcode, "probe": probe, "packfast": pack_fast, "checkfast": check_fast}[sys.argv[1]](**dict(a.split("=", 1) for a in sys.argv[2:]))
