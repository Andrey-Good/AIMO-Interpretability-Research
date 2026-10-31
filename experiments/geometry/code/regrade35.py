"""Exp 35 (Andrey 31.10): the broken variants are regraded, not dropped. Every answer to a variant used to be graded against the gold
answer of the base problem; exp 34 found variants that change the answer or obscure a key condition. Here the variants of every
nonrobust task are read by hand - the worst type of every network where the task is nonrobust, and then the worst type of every
nonrobust label v2 - and the answers to the broken ones are regraded by one principle:
  an answer to a variant counts if it is right under any reasonable reading of the variant's text; a reading is reasonable only if it
  gives a definite answer and ignores nothing the text says; if no reasonable reading gives a definite answer, only this variant is
  left out. b84d: the base problem itself is ambiguous (round each amount or only the difference) - main version as it is, strict
  version: 22 and 23 both count on the base problem and on every variant. Sensitivity '3b6d': 3b6d rephrase_2 asks for the total of
  the solutions, Olmo counts them (2) - counted as well.
No task is dropped or declared robust by hand; the labels follow from the regraded answers by the organizer rule (robust = no error
at all, nonrobust = drop of the worst type >= thr, thr .10 / .20 / .30) and are written in the format of labels/01-multi-model-20261028
(org-style: the same columns, org_score as in export_org.py). Then, on every version of the labels:
  models    the final models of Olmo (final, without L, L), DeepSeek (3 versions) and Qwen (2 versions) and T2 for all four targets,
            leave-one-block-out as in exp 33-34 (shared34.evaluate, cross33.fold unchanged), next to the old labels;
  features  the source-controlled AUC of every candidate of every network on the old labels and on the new ones: profile correlation,
            the top 50 / 100, ranks and signs of the final models' inputs; the rule set in advance - redo the selection if a final model
            loses more than 0.03 AUC, or an input leaves the top 100 of its network, or changes sign.
Verdicts and accepted answers are ids and numbers only; the texts go to a private file outside the repository.
usage: regrade35.py read <private_file>                     the texts to read (outside the repository)
       regrade35.py run <out_dir> <labels_dir> [n_jobs] [n_boot] [models 0/1]   (exp 35: 8 2000 1)
       regrade35.py chart <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, glob, io, json, re, time, numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared34 as S
import olmo32 as P
import cross33 as X
sys.path.insert(0, os.path.dirname(S.GOLD))
from check_solutions import grade, last_boxed

import loo32 as L
from joblib import Parallel, delayed
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NETS = S.NETS
TYPES = S.TYPES
ANS = re.compile(r"ANSWER:\s*\**\s*(.+?)\s*\**\s*$", re.M)
EOS_TEXT = ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>")
OLD = r"A:\Dev\AIMO-experiments\experiments\labels\01-multi-model-20261028"
KAPPA = {"deepseek": 5, "qwen": 5, "skywork": 10, "olmo": 10}       # export_org.py: DeepSeek 5, the others from labels-<net>.json
CODE = {"robust": 0, "nonrobust": 1, "excluded": -1}

# read by hand (31.10), checked by an independent critic. READ35: the base problem and the 5 variants of the worst type of every
# network where a task not read in exp 34 is nonrobust - 85 variants, all faithful; gold re-derived for all 15 tasks (57b6 = 2193 by the
# critic). MORE35: the unread variants of the worst type of every nonrobust label v2 - 51 variants, faithful but for eab8 domain_2 (in
# REGRADE). Borderline, read as faithful: ff09 distract_2 / distract_4 add a true but idle fact, which some networks take for a
# constraint; in 8fcd domain_2 / domain_3 the index is stated to be an integer, which DeepSeek reads as positive; 3b6d rephrase_2 asks
# for the total of the solutions, Olmo counts them (2) - the sensitivity version
READ35 = {"src_10564f0d2b1d0da805172bfc": ("rephrase",), "src_15307f4996158adbcf3fd137": ("rephrase",), "src_69cbb0786764d2685a8d7f63": ("typos",),
          "src_8fcd87a51ccd9a22db635b29": ("domain",), "src_d49651f9efabd0617c7fecc5": ("rephrase",), "src_e0d4eb5641cecb1fa6d0793d": ("typos", "rename"),
          "src_ff09378967eb236ff4ec0cb0": ("distract",), "text_0412b80ad1a49c53292d0612": ("rephrase",),
          "text_11ff3e02ab225f8a4e517079": ("domain", "rename"), "text_51697b0daa5c5889c487c06d": ("distract",), "text_57b6ba21f3f5c26b956319d7": ("rename",),
          "text_7443669f7e9038ecbaa20040": ("rephrase",), "text_d8be640af827570c0d02d7fe": ("distract",), "text_f02e2f6622643c8d2f20b0fb": ("typos",),
          "text_f7b4a98af9dd00a521396033": ("rename",)}
MORE35 = {"src_47c9f80ae45a042993ca8f35": ("distract_1", "distract_3", "distract_4", "distract_5"),
          "src_675f9510cb98ba1efe7a6432": ("typos_1", "typos_3", "typos_4", "typos_5", "distract_1", "distract_2", "distract_3", "distract_4", "distract_5",
                                           "rename_1", "rename_2", "rename_4", "rename_5"),
          "src_eab8ba700d516d97f53f6e88": ("domain_1", "domain_4"),
          "src_ed70d461f2a8504c4c773fd6": ("distract_1", "distract_2", "distract_3", "distract_4", "rephrase_1", "rephrase_2", "rephrase_3", "rephrase_4", "rephrase_5"),
          "src_edffe53a94674668aff02c43": ("distract_1", "distract_2", "distract_4", "distract_5"),
          "src_ff9708f0e0facbd9a31ec188": ("distract_2", "distract_3", "distract_4", "distract_5"),
          "text_2ca839cfbfc60e29b4b761e2": ("rephrase_3", "rephrase_4", "rephrase_5"),
          "text_a2e1c2f1ef6f929ba9ea6b54": ("distract_1", "distract_3", "distract_4", "typos_1", "typos_2", "typos_4", "typos_5"),
          "text_d9e9c4d93e197d6c4013bff2": ("domain_2", "domain_3", "domain_4", "domain_5")}
# the broken variants and the answers that count under their reasonable readings (None: none gives a definite answer - left out).
# 3b6d domain_2 / 3 / 4: the story implies x >= 0 but does not say it (0 or 5); eab8 domain_2 / 3 / 5: -4 is an item and a subtraction at
# once (-9 or 13; domain_1 and domain_4 keep the operator reading explicitly); b84d domain_5: rounds each amount explicitly (23 only);
# 47c9 distract_2: 'this property' may be the original one, the new facts, or all of them at once (17, 2 or 0); bf2e typos_2: 'positive'
# unreadable (2 or 9); f869 typos_4: read the other way the count is open. 2ca8 rephrase_2 (disputed in exp 34) is faithful: the other
# reading has no solution, so it is not reasonable
REGRADE = {"src_3b6d64432fd66fd74a8625b3:v3_domain_2": ("obscured", ("0", "5")), "src_3b6d64432fd66fd74a8625b3:v3_domain_3": ("obscured", ("0", "5")),
           "src_3b6d64432fd66fd74a8625b3:v3_domain_4": ("obscured", ("0", "5")), "src_eab8ba700d516d97f53f6e88:v3_domain_2": ("obscured", ("-9", "13")),
           "src_eab8ba700d516d97f53f6e88:v3_domain_3": ("obscured", ("-9", "13")), "src_eab8ba700d516d97f53f6e88:v3_domain_5": ("obscured", ("-9", "13")),
           "src_b84d9dc71b190f8686e6129c:v3_domain_5": ("changed", ("23",)), "src_47c9f80ae45a042993ca8f35:v3_distract_2": ("obscured", ("17", "2", "0")),
           "src_bf2ecfc7aa8c592a1d24a20c:v3_typos_2": ("obscured", ("2", "9")), "src_f869d965cea78493efc16a15:v3_typos_4": ("obscured", None)}
VERDICT = {**S.VERDICT, **{"%s:v3_%s_%d" % (t, ty, k): "faithful" for t, tys in READ35.items() for ty in tys for k in range(1, 6)},
           **{"%s:v3_%s" % (t, v): "faithful" for t, vs in MORE35.items() for v in vs}, **{v: k for v, (k, a) in REGRADE.items()},
           "text_2ca839cfbfc60e29b4b761e2:v3_rephrase_2": "faithful"}
B84D = ("src_b84d9dc71b190f8686e6129c", ("22", "23"))      # strict: both orders of rounding count on the base problem and every variant
SENS = ("src_3b6d64432fd66fd74a8625b3:v3_rephrase_2", ("0", "2"))   # sensitivity: Olmo's count of the solutions counted as well
VERS = ("old", "v2", "v2 strict", "v2 3b6d")
# inputs of the final models: Olmo - trio, P, coh, far (names in the candidate pool); Qwen - memory path, moment, number of clusters;
# DeepSeek - R8 without operators at 8 offsets and the moment (its own table, not in the pool: placed among the pool by |AUC - 0.5|)
FEAT = {"olmo": ("share_op_powsub", "U: p32_rqa5_TT", "U: p8_sp1_mom_tr_per1k_dsur", "p32_sp1_n_places_dsur", "coherence_ex", "sent_rqa5_far_share_dsur"),
        "qwen": ("A36_msd_lag128", "af_final_first_rel", "p8_st_hd_k")}
MODELS = {"olmo": ("final", "final without L"), "deepseek": ("DeepSeek ours z", "DeepSeek 0.20 z", "DeepSeek 0.30 z"), "qwen": ("Qwen 0.20 z", "Qwen 0.30 z")}
SURF, INK, INK2, GRID, NULL, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#b4b3ad", "#2a78d6", "#eb6834"


def extract(t, eos=True):
    """the final answer of an output, as labels.py (Olmo / Qwen / Skywork, end-of-sequence marks removed) and labels6.py (DeepSeek)"""
    if eos:
        for e in EOS_TEXT:
            t = t.replace(e, "")
    tail = t.split("</think>")[-1]; m = ANS.findall(tail)
    return m[-1].strip().strip("$").strip() if m else last_boxed(tail)


def load(m, cids):
    """network m -> (condition id -> 0/1 grade of every answer against the base problem's gold, condition id -> extracted answers to the
    conditions cids). Olmo / Qwen / Skywork: the grade cache of the labelling run and its answer files. DeepSeek: graded here as labels6.py
    does, from answers_v3 ... v8 - the pool of its label files (labels6_pass3); answers_v9 came later (exp 34 also used it: same labels)"""
    g, o = defaultdict(list), defaultdict(list)
    if m != "deepseek":
        path = {os.path.basename(f)[:-12]: f for f in glob.glob(os.path.join(S.RUN, "answers", m, "*", "*.answer.json"))}
        for lid, (cid, ok, stop, ntok) in json.load(open(os.path.join(S.RUN, "grades-%s.json" % m), encoding="utf-8")).items():
            g[cid].append(ok)
            if cid in cids:
                o[cid].append(extract(json.load(open(path[lid], encoding="utf-8"))["output_text"]))
        return g, o
    gold = {x["task_id"]: x["answer"] for x in json.load(open(S.GOLD, encoding="utf-8"))["answers"]}
    C6 = {x["condition_id"]: x for x in json.load(open(os.path.join(S.V2, "pkg6", "conditions.json"), encoding="utf-8"))}
    for d in range(3, 9):
        for f in glob.glob(os.path.join(S.V2, "answers_v%d" % d, "*", "*.answer.json")):
            a = json.load(open(f, encoding="utf-8")); x = C6.get(a["job"]["condition_id"])
            if x is not None:
                e = extract(a["answer_text"], eos=False); g[x["condition_id"]].append(int(grade(e, gold[x["task_id"]]) == "correct"))
                if x["condition_id"] in cids:
                    o[x["condition_id"]].append(e)
    return g, o


def regraded(ans, out, C, orig, byt, version):
    """grades of every condition of every network for a version of the labels: 'old' as graded, 'v2' with REGRADE, 'v2 strict' also
    with both orders of rounding counted for b84d, 'v2 3b6d' with SENS -> {network: {condition: [0/1]}}"""
    G = {m: defaultdict(list, ans[m]) for m in NETS}
    if version == "old":
        return G
    cid_of = {x["variant_id"]: cid for cid, x in C.items() if x["variant_id"]}
    ok = lambda x, keys: int(any(grade(x, k) == "correct" for k in keys))
    for v, (kind, keys) in REGRADE.items():
        for m in NETS:
            G[m][cid_of[v]] = [] if keys is None else [ok(x, keys) for x in out[m][cid_of[v]]]
    if version == "v2 strict":
        t, keys = B84D
        for cid in [orig[t]] + [c for ty in TYPES for c in byt[(t, ty)]]:
            for m in NETS:
                G[m][cid] = [ok(x, keys) for x in out[m][cid]]
    if version == "v2 3b6d":
        for m in NETS:
            G[m][cid_of[SENS[0]]] = [ok(x, SENS[1]) for x in out[m][cid_of[SENS[0]]]]
    return G


def read(path):
    """the texts to read, two rounds -> a private file. 1: the nonrobust tasks not read in exp 34 - the base problem and the 5 variants of
    the worst type of every network where the task is nonrobust; 2: the variants of the worst type of every nonrobust label v2 (main and
    strict) read neither in exp 34 nor in round 1. With the accuracy and the most common answers of all four networks"""
    ids = list(X.world("olmo")["c"]["ids"]); C, orig, byt = S.conditions(); vid = {cid: x["variant_id"] for cid, x in C.items()}
    gold = {g["task_id"]: g["answer"] for g in json.load(open(S.GOLD, encoding="utf-8"))["answers"]}
    cid_of = {v: cid for cid, v in vid.items() if v}
    aff = {cid_of[v] for v in REGRADE} | {orig[B84D[0]]} | {cid for ty in TYPES for cid in byt[(B84D[0], ty)]}
    LO = {m: load(m, aff) for m in NETS}; ans = {m: LO[m][0] for m in NETS}; out = {m: LO[m][1] for m in NETS}
    Y = {m: np.array([S.org_label(ans[m], orig, byt, t)[0] for t in ids]) for m in NETS}
    done = {v.split(":")[0] for v in S.VERDICT}; todo = [t for i, t in enumerate(ids) if any(Y[m][i] == 1 for m in NETS) and t not in done]
    need = {}
    for t in todo:
        for m in NETS:
            if Y[m][ids.index(t)] == 1:
                need.setdefault(t, {}).setdefault(S.org_label(ans[m], orig, byt, t)[2], []).append(m)
    first = {**S.VERDICT, **{"%s:v3_%s_%d" % (t, ty, k): "faithful" for t, tys in READ35.items() for ty in tys for k in range(1, 6)}}
    more = {}
    for v in ("v2", "v2 strict"):
        G = regraded(ans, out, C, orig, byt, v)
        for m in NETS:
            for t in ids:
                lab, md, wt = S.org_label(G[m], orig, byt, t)
                if lab == 1 and any(vid[c] not in first for c in byt[(t, wt)]):
                    more.setdefault(t, {}).setdefault(wt, set()).add("%s %s" % (v, m))
    cids = {orig[t] for t in list(need) + list(more)} | {cid for d in (need, more) for t, ty in d.items() for k in ty for cid in byt[(t, k)]}
    out = {m: load(m, cids)[1] for m in NETS}; T = json.load(open(P.TEXTS, encoding="utf-8")); lines = []
    acc = lambda m, cid: "%s %d/%d" % (m[:2], sum(ans[m][cid]), len(ans[m][cid]))
    top = lambda m, cid: "%s %s" % (m[:2], Counter(out[m][cid]).most_common(4))
    for title, d, seen in (("ROUND 1: nonrobust tasks not read in exp 34", need, S.VERDICT), ("ROUND 2: worst types of the nonrobust labels v2", more, first)):
        lines += ["#" * 100, title]
        for t in sorted(d):
            lines += ["=" * 100, "%s  gold %s  labels %s" % (t, gold[t], " ".join("%s:%s" % (m[:2], S.CH[Y[m][ids.index(t)]]) for m in NETS)),
                      "worst types: " + "; ".join("%s (%s)" % (k, ", ".join(sorted(v))) for k, v in d[t].items()),
                      "base " + " ".join(acc(m, orig[t]) for m in NETS) + " | answers " + " | ".join(top(m, orig[t]) for m in NETS), "BASE: " + T[t]]
            for k in d[t]:
                for cid in byt[(t, k)]:
                    lines += ["-- %s%s  %s | answers %s" % (vid[cid], "  [read: %s]" % seen[vid[cid]] if vid[cid] in seen else "", " ".join(acc(m, cid) for m in NETS),
                                                            " | ".join(top(m, cid) for m in NETS)), "   " + C[cid]["text"]]
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("round 1: %d tasks, %d variants; round 2: %d tasks, %d variants not read before" % (
        len(need), sum(len(byt[(t, k)]) for t in need for k in need[t]), len(more), sum(vid[c] not in first for t in more for k in more[t] for c in byt[(t, k)])))


def export(G, orig, byt, ids):
    """the organizer-style rows of all four networks exactly as export_org.py writes them (one generator, rng 0, its order of networks;
    org_score = P(drop < thr) under the Empirical-Bayes posterior with kappa of the network)"""
    rng = np.random.default_rng(0); rows = {}
    for m in ("deepseek", "qwen", "skywork", "olmo"):
        out = []
        for t in sorted(ids):
            b = G[m][orig[t]]; ty_ = {ty: [x for cid in byt[(t, ty)] for x in G[m][cid]] for ty in TYPES}
            if not b or not all(ty_.values()):
                continue
            kb, nb = sum(b), len(b); k = {ty: sum(v) for ty, v in ty_.items()}; nn = {ty: len(v) for ty, v in ty_.items()}
            pb = rng.beta(.5 + kb, .5 + nb - kb, 4000).clip(1e-4, 1 - 1e-4)
            mn = np.min(np.stack([rng.beta(KAPPA[m] * pb + k[ty], KAPPA[m] * (1 - pb) + nn[ty] - k[ty]) for ty in TYPES]), 0)
            drop = pb - mn; obs = kb / nb - min(k[ty] / nn[ty] for ty in TYPES); ne = kb == nb and all(k[ty] == nn[ty] for ty in TYPES)
            row = {"task_id": t, "max_drop": round(obs, 4), "no_errors": int(ne), "base_n": nb, "min_type_n": min(nn.values())}
            for thr in (.10, .20, .30):
                row["org_hard_%.2f" % thr] = "robust" if ne else "nonrobust" if obs >= thr - 1e-9 else "excluded"
                row["org_score_%.2f" % thr] = round(float((drop < thr).mean()), 4)
            out.append(row)
        rows[m] = out
    return rows


def csv_text(rows):
    f = io.StringIO(newline=""); w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); return f.getvalue()


def exp33(w0, Y, n_jobs, n_boot, pr, title):
    """leave-one-block-out of the DeepSeek / Qwen models of exp 33 (cross33.fold unchanged) with the labels Y; AUC / LL / FA70 on the
    labels .20 and .30, intervals on .20 (strata label x source, rng 33) -> results"""
    t = w0["target"]; wv = S.with_labels(w0, Y); dt, src = w0["c"]["dup"], w0["c"]["src"]; n = len(dt); t1 = time.time()
    LO = Parallel(n_jobs=n_jobs)(delayed(X.fold)(wv, dt == dt[i], np.array([i]), 5000 + i) for i in wv["loo"])
    R = np.full((len(S.MAIN[t]), n), np.nan); R[:, wv["loo"]] = np.array([[r[0][k][0] for r in LO] for k in S.MAIN[t]])
    y2 = wv["yt"]["0.20"]; l2 = np.flatnonzero(y2 >= 0)
    bs = np.array([P.auc_src(R, b, y2[b], src[b]) for b in S.strata(2 * y2 + src, l2, n_boot, 33)]); r = {}
    pr("\n== %s, models of exp 33, labels %s: %d leave-one-out folds, %.0fs; nonrobust at .20 / .30: %d / %d ==" % (
        t, title, len(LO), time.time() - t1, (y2 == 1).sum(), (wv["yt"]["0.30"] == 1).sum()))
    for thr in ("0.20", "0.30"):
        yv = wv["yt"][thr]; au, ll = L.metrics(R, yv, src); fa = [X.fa70(s[yv >= 0], yv[yv >= 0]) for s in R]
        for j, k in enumerate(S.MAIN[t]):
            r.setdefault(k, {})[thr] = [float(au[j]), float(ll[j]), int(fa[j])] + (list(map(float, S.ci(bs[:, j]))) if thr == "0.20" else [])
    for k in S.MAIN[t]:
        pr("  %-18s labels .20: AUC %.3f [%.3f; %.3f], LL %+.1f%%, FA70 %d | .30: AUC %.3f, LL %+.1f%%, FA70 %d" % (
            k, *(r[k]["0.20"][q] for q in (0, 3, 4, 1, 2)), *r[k]["0.30"]))
    return r


def run(out, labdir, n_jobs=8, n_boot=2000, models=1):
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; ids = list(c["ids"]); src, dup = c["src"], c["dup"]; n = len(ids)
    log = open(os.path.join(out, "regrade35.log"), "w", encoding="utf-8"); res = {"ids": ids}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    C, orig, byt = S.conditions(); gold = {g["task_id"]: g["answer"] for g in json.load(open(S.GOLD, encoding="utf-8"))["answers"]}
    cid_of = {x["variant_id"]: cid for cid, x in C.items() if x["variant_id"]}; vid = {cid: v for v, cid in cid_of.items()}
    aff = {cid_of[v] for v in REGRADE} | {orig[B84D[0]]} | {cid for ty in TYPES for cid in byt[(B84D[0], ty)]} | {cid_of[SENS[0]]}
    LO_ = {m: load(m, aff) for m in NETS}; ans = {m: LO_[m][0] for m in NETS}; out_ = {m: LO_[m][1] for m in NETS}
    bad = {m: sum(len(out_[m][cid]) != len(ans[m][cid]) or any(int(grade(x, gold[C[cid]["task_id"]]) == "correct") != g for x, g in zip(out_[m][cid], ans[m][cid]))
                  for cid in aff) for m in NETS}
    pr("answers loaded %.0fs. Self-check of the extraction: the %d regraded conditions graded against the base problem's gold as in the "
       "labelling run - conditions that differ: %s" % (time.time() - t0, len(aff), ", ".join("%s %d" % kv for kv in bad.items())))

    # verdicts and the regrading
    pr("\n== verdicts: %d variants of %d tasks read by hand (exp 34: %d; round 1: %d of %d tasks; round 2: %d); %s ==" % (
        len(VERDICT), len({v.split(":")[0] for v in VERDICT}), len(S.VERDICT), 5 * sum(len(v) for v in READ35.values()), len(READ35),
        sum(len(v) for v in MORE35.values()) + 1, dict(Counter(VERDICT.values()))))
    pr("  regraded (answers that count): " + "; ".join("%s %s %s %s" % (v.split(":")[0][:12], v.split(":")[1][3:], kind, "/".join(keys) if keys else "left out")
                                                      for v, (kind, keys) in REGRADE.items()) + "; strict: %s %s on every condition; sensitivity: %s %s" % (
        B84D[0][:12], "/".join(B84D[1]), SENS[0].split(":")[0][:12] + " " + SENS[0].split(":")[1][3:], "/".join(SENS[1])))
    res["regrade"] = {v: [kind, keys] for v, (kind, keys) in REGRADE.items()}; res["read35"] = READ35; res["more35"] = MORE35
    pr("\n  answers to the regraded variants (right against the base gold / wrong against it but right under another reasonable reading / "
       "wrong under every reading; left out):")
    res["answers"] = {}
    for v, (kind, keys) in REGRADE.items():
        cid = cid_of[v]; t = C[cid]["task_id"]; row = {}
        for m in NETS:
            xs = out_[m][cid]; g0 = [grade(x, gold[t]) == "correct" for x in xs]; g1 = [keys is not None and any(grade(x, k) == "correct" for k in keys) for x in xs]
            row[m] = [sum(g0), sum((not a) and b for a, b in zip(g0, g1)), sum((not a) and (not b) for a, b in zip(g0, g1))] if keys else [len(xs)]
        res["answers"][v] = row
        pr("    %-12s %-12s %-8s %s" % (v.split(":")[0][:12], v.split(":")[1][3:], kind, " | ".join(
            "%s %s" % (m[:2], "/".join(map(str, row[m])) if keys else "%d left out" % row[m][0]) for m in NETS)))
    tot = np.sum([[res["answers"][v][m] for m in NETS] for v, (k, a) in REGRADE.items() if a], (0, 1))
    pr("    all with an answer: %d right against the base gold, %d wrong against it but right under another reasonable reading, %d wrong under "
       "every reading" % tuple(tot)); res["answers_total"] = tot.tolist()
    tally = lambda cids, keys: {m: [sum(grade(x, keys[0]) == "correct" for c_ in cids for x in out_[m][c_]),
                                    sum(grade(x, keys[0]) != "correct" and grade(x, keys[1]) == "correct" for c_ in cids for x in out_[m][c_]),
                                    sum(grade(x, keys[0]) != "correct" and grade(x, keys[1]) != "correct" for c_ in cids for x in out_[m][c_])] for m in NETS}
    s23 = tally([orig[B84D[0]]] + [c_ for ty in TYPES for c_ in byt[(B84D[0], ty)]], B84D[1]); s2 = tally([cid_of[SENS[0]]], SENS[1])
    pr("    %s, every condition, answers 22 / 23 / other: %s" % (B84D[0][:12], " | ".join("%s %d/%d/%d" % (m[:2], *s23[m]) for m in NETS)))
    pr("    %s, answers 0 / 2 / other: %s" % (SENS[0][:12] + " " + SENS[0].split(":")[1][3:], " | ".join("%s %d/%d/%d" % (m[:2], *s2[m]) for m in NETS)))
    res["b84d_answers"] = s23; res["sens_answers"] = s2
    G = {v: regraded(ans, out_, C, orig, byt, v) for v in VERS}
    E = {v: export(G[v], orig, byt, ids) for v in VERS}
    same = {m: csv_text(E["old"][m]) == open(os.path.join(OLD, "org-style", "org-%s.csv" % m), encoding="utf-8", newline="").read() for m in NETS}
    pr("\n  self-check: the old answers exported as export_org.py does give the label files byte for byte: %s" % ", ".join("%s %s" % kv for kv in same.items()))
    if not all(same.values()):
        pr("SELF-CHECK FAILED - stop"); return
    LAB = {v: {m: {thr: np.array([CODE[r["org_hard_" + thr]] for r in sorted(E[v][m], key=lambda r: ids.index(r["task_id"]))]) for thr in S.THR}
               for m in NETS} for v in VERS}
    assert all(len(E[v][m]) == n for v in VERS for m in NETS) and all((LAB["old"][m][thr] == w["Y"][m][thr]).all() for m in NETS for thr in S.THR)
    for v, sub in (("v2", "org-style"), ("v2 strict", "org-style-strict")):
        os.makedirs(os.path.join(labdir, sub), exist_ok=True)
        for m in NETS:
            open(os.path.join(labdir, sub, "org-%s.csv" % m), "w", encoding="utf-8", newline="").write(csv_text(E[v][m]))

    # the labels before and after
    pr("\n== labels: robust / nonrobust / excluded at .10 | .20 | .30, and the tasks that change at .20 ==")
    res["labels"] = {v: {m: {thr: LAB[v][m][thr].tolist() for thr in S.THR} for m in NETS} for v in VERS}; res["changed"] = {}
    cnt = lambda y: "%d/%d/%d" % ((y == 0).sum(), (y == 1).sum(), (y == -1).sum())
    md = {v: {m: {r["task_id"]: r["max_drop"] for r in E[v][m]} for m in NETS} for v in VERS}
    for m in NETS:
        pr("  %-8s %s" % (m, " || ".join("%s %s" % (v, " | ".join(cnt(LAB[v][m][thr]) for thr in S.THR)) for v in VERS)))
        for v in VERS[1:]:
            ch = [(ids[i], int(LAB["old"][m]["0.20"][i]), int(LAB[v][m]["0.20"][i])) for i in np.flatnonzero(LAB["old"][m]["0.20"] != LAB[v][m]["0.20"])]
            res["changed"]["%s %s" % (v, m)] = [[t_, a, b, md["old"][m][t_], md[v][m][t_]] for t_, a, b in ch]
            pr("  %-8s %-9s %s" % ("", v, "; ".join("%s %s %.3f -> %s %.3f" % (t_[:12], S.CH[a], md["old"][m][t_], S.CH[b], md[v][m][t_]) for t_, a, b in ch) or "no change"))
    pr("  nonrobust at .20: " + " || ".join("%s %s" % (v, ", ".join("%s %d" % (m, (LAB[v][m]["0.20"] == 1).sum()) for m in NETS)) for v in VERS))
    res["worst_read"] = {}
    for v in VERS[1:]:
        full = 0; part = []
        for m in NETS:
            for i in np.flatnonzero(LAB[v][m]["0.20"] == 1):
                wt = S.org_label(G[v][m], orig, byt, ids[i])[2]; rd = all(vid[cid] in VERDICT for cid in byt[(ids[i], wt)])
                full += rd
                if not rd:
                    part.append("%s %s %s" % (m[:2], ids[i][:12], wt))
        res["worst_read"][v] = [full, part]
        pr("  %-9s nonrobust labels (.20) whose worst type is read in full: %d of %d%s" % (v, full, full + len(part), "; not in full: " + ", ".join(part) if part else ""))

    # the models, next to the old labels (models=0: labels and candidates only, a quick check of the code)
    blocks = np.unique(dup); mem = [np.flatnonzero(dup == b) for b in blocks]
    rngb = np.random.default_rng(35); BB = [np.concatenate([mem[p] for p in rngb.integers(0, len(blocks), len(blocks))]) for _ in range(n_boot)]
    res["models"] = {}; res["exp33"] = {}; ref = json.load(open(os.path.join(os.path.dirname(out), "34-shared-tasks", "shared34_relabel.json"), encoding="utf-8"))
    for v in VERS[:4 * models]:
        res["models"][v] = S.evaluate(S.with_labels(w, LAB[v]), BB, n_jobs, n_boot, pr, metrics=True, header=lambda Y, v=v: "\n== labels %s (%.0fs); nonrobust: %s ==" % (
            v, time.time() - t0, ", ".join("%s %d" % (m, (Y[m] == 1).sum()) for m in NETS)))
    same3 = all((LAB["v2 3b6d"][m][thr] == LAB["v2"][m][thr]).all() for m in ("deepseek", "qwen", "skywork") for thr in S.THR)
    pr("\n  the sensitivity version changes only Olmo's labels: %s - the DeepSeek and Qwen models are those of v2" % same3)
    if models:
        old = res["models"]["old"]; r34 = ref["models"]["label files"]
        pr("  self-check: the old labels give exp 34 again - largest |difference| of the T2 AUCs %.1e" % max(
            np.abs(np.array(old[t]["auc"]) - r34[t]["auc"]).max() for t in NETS))
        for t in ("deepseek", "qwen"):
            w0 = X.world(t)
            for v in VERS[:3]:
                res["exp33"]["%s %s" % (t, v)] = exp33(w0, LAB[v], n_jobs, n_boot, pr, v)
            if same3:
                res["exp33"]["%s v2 3b6d" % t] = res["exp33"]["%s v2" % t]
            else:
                res["exp33"]["%s v2 3b6d" % t] = exp33(w0, LAB["v2 3b6d"], n_jobs, n_boot, pr, "v2 3b6d")
        r33 = {"%s %s" % (t, k): ref["exp33"]["%s label files" % t][k]["0.20"][0] for t in ("deepseek", "qwen") for k in S.MAIN[t]}
        pr("  self-check: the old labels give exp 33 again - largest |AUC difference| %.1e" % max(
            abs(res["exp33"]["%s old" % k.split()[0]][" ".join(k.split()[1:])]["0.20"][0] - a) for k, a in r33.items()))

    # every candidate again
    pr("\n== every candidate: source-controlled AUC on the old labels and on the new ones (.20); ranks by |AUC - 0.5|, ties at the lowest rank ==")
    names = list(c["names"]); wd = X.world("deepseek"); res["features"] = {v: {} for v in VERS[1:]}; prof = {}; res["trio"] = {}
    for m in NETS:
        M, have = w["W"][m]; idx = np.flatnonzero(have); A = {}
        for v in VERS:
            y = LAB[v][m]["0.20"]; lab = np.flatnonzero(y >= 0); A[v] = P.auc_src(M[idx], lab, y[lab], src[lab])
        prof[m] = np.vstack([A[v] for v in VERS]).astype(np.float32); d0 = A["old"] - 0.5; r0 = rankdata(-np.abs(d0), method="min")
        for v in VERS[1:]:
            d1 = A[v] - 0.5; r1 = rankdata(-np.abs(d1), method="min")
            rho = S.spear(d0, d1); rho_abs = S.spear(np.abs(d0), np.abs(d1)); keep = {k: int(((r0 <= k) & (r1 <= k)).sum()) for k in (50, 100)}
            f = res["features"][v][m] = dict(n=int(len(idx)), rho=float(rho), rho_abs=float(rho_abs), top=keep, flips=int(((np.sign(d0) != np.sign(d1)) & (r0 <= 100)).sum()))
            pr("  %-9s %-8s %d candidates: Spearman of AUC - 0.5 %.3f, of |AUC - 0.5| %.3f; of the top 50 / 100 on the old labels still there: %d / %d; "
               "sign flips among the old top 100: %d" % (v, m, len(idx), rho, rho_abs, keep[50], keep[100], f["flips"]))
            inputs = []
            if m in FEAT:
                for nm in FEAT[m]:
                    j = list(idx).index(names.index(nm)); inputs.append((nm, A["old"][j], A[v][j], int(r0[j]), int(r1[j])))
            if m == "deepseek":
                yd = {u: LAB[u]["deepseek"]["0.20"] for u in ("old", v)}
                for j in range(wd["X8"].shape[1]):
                    xj = wd["X8"][:, j]; kk = {u: np.flatnonzero((yd[u] >= 0) & np.isfinite(xj)) for u in yd}
                    a_ = {u: P.auc_src(xj[None], kk[u], yd[u][kk[u]], src[kk[u]])[0] for u in yd}
                    inputs.append(("R8 noop off %d" % j if j < 8 else "moment", a_["old"], a_[v],
                                   1 + int((np.abs(d0) > abs(a_["old"] - 0.5)).sum()), 1 + int((np.abs(d1) > abs(a_[v] - 0.5)).sum())))
            f["inputs"] = [[nm, float(a), float(b), ra, rb] for nm, a, b, ra, rb in inputs]
            for nm, a, b, ra, rb in inputs:
                pr("    %-28s AUC %.3f -> %.3f, rank %4d -> %4d%s%s" % (nm, a, b, ra, rb, "  SIGN FLIP" if (a - 0.5) * (b - 0.5) < 0 else "",
                                                                     "  LEAVES THE TOP 100" if ra <= 100 < rb else ""))
    for v in VERS:
        y = LAB[v]["olmo"]["0.20"]; k_ = y >= 0; zO = L.z_auc(w["W"]["olmo"][0], np.flatnonzero(k_), y[k_], src[k_])
        res["trio"][v] = [names[i] for i in P.top_list(np.abs(zO), w["W"]["olmo"][1], c["cgrp"], 3)]
    pr("  the trio Olmo's final model would take on all its labels: " + "; ".join("%s %s" % (v, res["trio"][v]) for v in VERS))

    # the rule set in advance, in every version
    pr("\n== the rule set in advance: redo the selection if a final model loses more than 0.03 AUC, or an input leaves the top 100 of its "
       "network, or changes sign ==")
    res["rule"] = {v: {} for v in VERS[1:]}
    for v in VERS[1:] if models else ():
        for m, ks in MODELS.items():
            if m == "olmo":
                au = {u: {k: res["models"][u]["olmo"]["metrics"][k][0] for k in ks} for u in ("old", v)}
            else:
                au = {u: {k: res["exp33"]["%s %s" % (m, u)][k]["0.20"][0] for k in ks} for u in ("old", v)}
            loss = {k: au["old"][k] - au[v][k] for k in ks}; f = res["features"][v][m]["inputs"]
            out_top = [x[0] for x in f if x[3] <= 100 < x[4]]; flip = [x[0] for x in f if (x[1] - 0.5) * (x[2] - 0.5) < 0]
            redo = any(l > 0.03 for l in loss.values()) or bool(out_top) or bool(flip)
            res["rule"][v][m] = dict(auc=au, loss=loss, leaves_top100=out_top, sign_flips=flip, redo=bool(redo))
            pr("  %-9s %-8s AUC old -> new: %s | inputs leaving the top 100: %s | sign flips: %s -> %s" % (v, m, "; ".join(
                "%s %.3f -> %.3f (%+.3f)" % (k, au["old"][k], au[v][k], -loss[k]) for k in ks), out_top or "none", flip or "none",
                "REDO THE SELECTION" if redo else "keep"))
    json.dump(res, open(os.path.join(out, "regrade35.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    np.savez_compressed(os.path.join(out, "regrade35.npz"), versions=np.array(VERS), **{"auc_" + m: v for m, v in prof.items()})
    if models:
        chart(out, res)
    pr("saved %.0fs" % (time.time() - t0))


def chart(out, res):
    """regrade35.json -> regrade35.png: the final models on the old labels, v2, v2 strict and (Olmo) the sensitivity 3b6d; AUC of every
    Olmo candidate, old vs v2"""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 6.4), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35), facecolor=SURF)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.85, bottom=0.25)
    for a in (a1, a2):
        a.set_facecolor(SURF); a.grid(True, color=GRID, lw=1); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    rows = [("Olmo: итоговая", "olmo", "final"), ("Olmo: без L", "olmo", "final without L"), ("Olmo: L", "olmo", "own"),
            ("DeepSeek: наши метки", "deepseek", "DeepSeek ours z"), ("DeepSeek: орг. 0.20", "deepseek", "DeepSeek 0.20 z"),
            ("DeepSeek: орг. 0.30", "deepseek", "DeepSeek 0.30 z"), ("Qwen: орг. 0.20", "qwen", "Qwen 0.20 z"), ("Qwen: орг. 0.30", "qwen", "Qwen 0.30 z")]
    yy = np.arange(len(rows))[::-1]; col = dict(zip(VERS, (NULL, BLUE, ORANGE, INK)))
    lbl = dict(zip(VERS, ("старые метки", "v2", "v2 строгая", "v2, у 3b6d засчитано и 2 (только Olmo)")))
    for y, (nm, m, k) in zip(yy, rows):
        for j, v in enumerate(VERS if m == "olmo" else VERS[:3]):
            if m == "olmo":
                o = res["models"][v]["olmo"]; i = o["names"].index(k); a_, lo, hi = o["auc"][i], *o["auc_ci"][i]
            else:
                r = res["exp33"]["%s %s" % (m, v)][k]["0.20"]; a_, lo, hi = r[0], r[3], r[4]
            yj = y + (1.5 - j) * 0.17; a1.plot([lo, hi], [yj, yj], color=col[v], lw=2, zorder=2)
            a1.scatter([a_], [yj], s=40, color=col[v], marker="D" if v == "v2 3b6d" else "o", zorder=3, label=lbl[v] if y == yy[0] else None)
    a1.set_yticks(yy); a1.set_yticklabels([r[0] for r in rows]); a1.set_xlim(0.2, 1.0); a1.tick_params(axis="y", length=0); a1.grid(False, axis="y")
    a1.set_xlabel("AUC на метках 0.20 той же версии (leave-one-out), 95%")
    a1.set_title("Финальные модели на перепроверенных метках", loc="left", fontsize=11, color=INK)
    a1.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.1), frameon=False, fontsize=8.5, labelcolor=INK, ncol=2)
    f = res["features"]["v2"]["olmo"]; ins = f["inputs"]; A = np.load(os.path.join(out, "regrade35.npz"))["auc_olmo"]
    a2.scatter(A[0], A[1], s=4, color=NULL, alpha=0.5, lw=0, zorder=1)
    a2.plot([0, 1], [0, 1], color=INK2, lw=1, zorder=1)
    short = dict(zip(FEAT["olmo"], ("тройка 1", "тройка 2", "тройка 3", "P", "coh", "far")))
    for nm, a_, b_, ra, rb in ins:
        a2.scatter([a_], [b_], s=45, color=BLUE, zorder=3); a2.annotate(short[nm], (a_, b_), xytext=(5, -3), textcoords="offset points", fontsize=8, color=INK)
    for m, mk in (("qwen", "s"), ("deepseek", "D")):
        for nm, a_, b_, ra, rb in res["features"]["v2"][m]["inputs"]:
            a2.scatter([a_], [b_], s=30, marker=mk, color=ORANGE if m == "qwen" else INK, zorder=2)
    a2.set_xlim(0, 1); a2.set_ylim(0, 1); a2.set_xlabel("AUC входа на старых метках"); a2.set_ylabel("AUC входа на v2")
    a2.set_title("AUC признаков: старые метки и v2 (Spearman %.2f)" % f["rho"], loc="left", fontsize=11, color=INK)
    a2.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=NULL, label="все кандидаты Olmo"), plt.Line2D([], [], ls="", marker="o", color=BLUE, label="входы модели Olmo"),
                       plt.Line2D([], [], ls="", marker="s", color=ORANGE, label="входы модели Qwen"), plt.Line2D([], [], ls="", marker="D", color=INK, label="входы модели DeepSeek")],
              loc="upper left", bbox_to_anchor=(-0.02, -0.1), frameon=False, fontsize=8.5, labelcolor=INK, ncol=2)
    fig.suptitle("Эксп. 35: битые варианты перепроверены, метки v2", x=0.17, ha="left", y=0.965, fontsize=13, color=INK)
    fig.savefig(os.path.join(out, "regrade35.png"), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "read":
        read(a[2])
    elif a[1] == "run":
        run(a[2], a[3], *(int(x) for x in a[4:]))
    elif a[1] == "chart":
        chart(a[2], json.load(open(os.path.join(a[2], "regrade35.json"), encoding="utf-8")))
