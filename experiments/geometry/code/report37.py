"""Exps 37-40: tables, json and the chart of a network's search (search37 caches) -> <out>/report_<net>.log / .json / .png.
Leave-one-block-out on .20 v2: AUC [95%], LL (loo32.metrics: 1-D calibration on the other labelled tasks' .20 labels), FA70;
paired bootstrap (strata label x source, 2000, rng 33) of dAUC against the reference with 90% / 95% intervals, dLL, dFA70; the 200
thirds; the null of the whole pipeline (labels permuted inside network x source) per pipeline and for the best of the grid; the
search chosen inside every fold (meta); the places of every nonrobust task; the label versions (Olmo).
usage: report37.py <net> <out> [versions 0/1]"""
import os, sys, json, pickle, glob, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
import loo32 as L
import olmo32 as P
import cross33 as X
import shared34 as S
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID, NULL, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#b4b3ad", "#2a78d6", "#eb6834"
NB = 2000


def boot(full, y, src, lab):
    BT = S.strata(2 * y + src, lab, NB, 33)
    return np.array([P.auc_src(full, b, y[b], src[b]) for b in BT]), BT


def fa_boot(s, y, BT):
    return np.array([X.fa70(s[b], y[b]) for b in BT])


def places(s, y):
    """for every nonrobust task: how many robust tasks score at least as high"""
    neg = s[y == 0]; return {int(i): int((neg >= s[i]).sum()) for i in np.flatnonzero(y == 1)}


def run(t, out, versions=1):
    w = Q.world(t); c = w["c"]; ids = c["ids"]; names = c["names"]; y = w["yt"]["0.20"]; src = c["src"]; lab = np.flatnonzero(y >= 0)
    log = open(os.path.join(out, "report_%s.log" % t), "w", encoding="utf-8"); res = {"net": t}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    pn, full, inf = Q.loo_scores(w, Q.cdir(out, w, "loo"))
    # the search chosen inside every fold
    md = Q.cdir(out, w, "meta"); mf = sorted(glob.glob(os.path.join(md, "b*.pkl"))); choice = {}
    if mf and len(mf) == len(Q.blocks_of(w)):
        meta = np.full(len(y), np.nan); ld = Q.cdir(out, w, "loo")
        for f in mf:      # the chosen pipeline's score standardised in its fold (z over the labelled tasks): pipelines differ in scale
            r = pickle.load(open(f, "rb")); b = int(os.path.basename(f)[1:4]); best = r["cands"][int(np.argmax(r["inner"]))]; choice[b] = best
            sb = pickle.load(open(os.path.join(ld, "b%03d.pkl" % b), "rb"))[0][best].astype(float); sb = (sb - sb[lab].mean()) / (sb[lab].std() + 1e-9)
            for i in np.flatnonzero((c["dup"] == b) & (y >= 0)):
                meta[i] = sb[i]
        pn = pn + ["chosen in the fold"]; full = np.vstack([full, meta[None]])
    A, LLg = L.metrics(full, y, src); FA = [X.fa70(s[lab], y[lab]) for s in full]
    BA, BT = boot(full, y, src, lab)
    refs = [r for r in Q.REFS[t] + ["srclen"] if r in pn]
    main_refs = {"olmo": ["cur final", "cur final .10"], "deepseek": ["cur DeepSeek ours z", "cur DeepSeek .20 z", "cur DeepSeek .30 z"],
                 "qwen": ["cur Qwen .20 z", "cur Qwen .30 z"]}.get(t, [Q.REF0[t]])
    ref = max(main_refs, key=lambda r: A[pn.index(r)]); ir = pn.index(ref)
    res.update(ref=ref, nonrobust=int((y == 1).sum()), robust=int((y == 0).sum()), models={})
    fb = {k: fa_boot(full[pn.index(k)], y, BT) for k in [ref]}
    pr("%s, labels .20 v2: %d nonrobust / %d robust; leave-one-block-out over %d blocks; reference for the rule: %s" % (
        t, (y == 1).sum(), (y == 0).sum(), len(Q.blocks_of(w)), ref))
    # thirds
    tdir = Q.cdir(out, w, "thirds_%d" % len(Q.all_pipes(t))); td = sorted(glob.glob(os.path.join(tdir, "s*.pkl")))
    if not td:
        other = [d for d in glob.glob(os.path.join(out, "cache", "%s_v2_thirds_*" % t)) if not d.endswith("_fix")]
        pr("WARNING: no thirds in %s (the number of pipelines changed?); found: %s" % (os.path.basename(tdir), [os.path.basename(d) for d in other]))
    TH = None
    if td:
        sp = Q.splits_of(w, len(td)); TH = {}
        th = [pickle.load(open(f, "rb")) for f in td]
        for k in [k for k in th[0] if not k.startswith("_")]:
            TH[k] = np.array([__import__("own32").third_metrics(r[k], y, src, s[0]) for r, s in zip(th, sp)])
    # null
    nd = Q.cdir(out, w, "null"); nf = sorted(glob.glob(os.path.join(nd, "p*.pkl"))); NL = [pickle.load(open(f, "rb")) for f in nf]
    npipes = NL[0]["pipes"] if NL else []
    pr("\n%-40s | LOO: AUC [95%%]        LL      FA70 | d vs %s: AUC [90%%] [95%%]   dLL   dFA70 | third: AUC  FA70  better | null: 95%% p" % ("pipeline", ref))
    for i, k in enumerate(pn):
        d = BA[:, i] - BA[:, ir]; ci90, ci95 = np.percentile(d, [5, 95]), np.percentile(d, [2.5, 97.5])
        r = dict(auc=float(A[i]), ci=list(map(float, S.ci(BA[:, i]))), ll=float(LLg[i]), fa70=int(FA[i]), d_auc=float(A[i] - A[ir]),
                 d90=list(map(float, ci90)), d95=list(map(float, ci95)), d_ll=float(LLg[i] - LLg[ir]), d_fa=int(FA[i] - FA[ir]))
        r["better"] = bool(r["d_auc"] > 0 and ci90[0] > 0 and r["d_ll"] >= 0)
        if TH is not None and k in TH:
            r["third"] = [float(TH[k][:, 0].mean()), float(TH[k][:, 0].std()), float(np.nanmean(TH[k][:, 1]))]
            if ref in TH:
                r["third_better"] = float((TH[k][:, 0] > TH[ref][:, 0]).mean()); r["third_d"] = float((TH[k][:, 0] - TH[ref][:, 0]).mean())
        if k in npipes:
            na = np.array([n["auc"][npipes.index(k)] for n in NL]); r["null"] = [float(np.median(na)), float(np.percentile(na, 95)),
                                                                                 float((1 + (na >= A[i]).sum()) / (1 + len(na)))]
        res["models"][k] = r
        th_ = " | %.3f %4.1f %.2f" % (*r["third"][::2], r.get("third_better", np.nan)) if "third" in r else " |"
        nu = " | %.3f %.3f" % tuple(r["null"][1:]) if "null" in r else ""
        pr("%-40s | %.3f [%.3f; %.3f] %+6.1f%% %4d | %+.3f [%+.3f; %+.3f] [%+.3f; %+.3f] %+6.1f %+4d%s%s%s" % (
            k, A[i], *r["ci"], LLg[i], FA[i], r["d_auc"], *ci90, *ci95, r["d_ll"], r["d_fa"], th_, nu, "  BETTER" if r["better"] else ""))
    # other references
    for rr in refs:
        if rr == ref:
            continue
        j = pn.index(rr); res.setdefault("vs", {})[rr] = {}
        for k in [Q.PRIMARY, "chosen in the fold", "R4 10", "R4 10 + L3 .20", "R4 10 + srclen", "%s + R4 10" % Q.REF0[t], "%s + L4 .20" % Q.REF0[t]]:
            if k in pn:
                i = pn.index(k); d = BA[:, i] - BA[:, j]
                res["vs"][rr][k] = [float(A[i] - A[j]), *map(float, np.percentile(d, [5, 95])), float(LLg[i] - LLg[j]), int(FA[i] - FA[j])]
                pr("  %s vs %s: dAUC %+.3f [90%% %+.3f; %+.3f], dLL %+.1f, dFA70 %+d" % (k, rr, *res["vs"][rr][k]))
    if NL:
        real_max = max(A[pn.index(k)] for k in npipes); nm = np.array([np.max(n["auc"]) for n in NL])
        best_k = max(npipes, key=lambda k: A[pn.index(k)])
        res["grid_null"] = dict(n=len(NL), real_best=best_k, real_max=float(real_max), null_med=float(np.median(nm)), null_95=float(np.percentile(nm, 95)),
                                p=float((1 + (nm >= real_max).sum()) / (1 + len(nm))), null_max=nm.tolist(),
                                primary=[float(n["auc"][npipes.index(Q.PRIMARY)]) for n in NL])
        pr("\nnull of the whole search (%d permutations): best of the %d candidates on the real labels %s %.3f; on the null: median %.3f, 95%% %.3f; p %.3f" % (
            len(NL), len(npipes), best_k, real_max, np.median(nm), np.percentile(nm, 95), res["grid_null"]["p"]))
        pa = np.array(res["grid_null"]["primary"]); pr("  primary %s on the null: median %.3f, 95%% %.3f, max %.3f" % (Q.PRIMARY, np.median(pa), np.percentile(pa, 95), pa.max()))
    if choice:
        res["chosen"] = Counter(choice.values()).most_common(); pr("\nchosen inside the folds (inner splits, 1/3 held out; Olmo 8, the others 5): %s" % res["chosen"][:10])
    # places of the nonrobust tasks
    show = [k for k in [ref] + [r for r in main_refs if r != ref] + [Q.PRIMARY, "chosen in the fold"] if k in pn]
    best_search = max([k for k in pn if k in npipes] or [Q.PRIMARY], key=lambda k: A[pn.index(k)])
    show += [best_search] if best_search not in show else []
    pl = {k: places(full[pn.index(k)], y) for k in show}; res["places"] = {k: {ids[i]: v for i, v in d.items()} for k, d in pl.items()}
    thr70 = {k: sorted(d.values())[int(np.ceil(0.7 * len(d))) - 1] for k, d in pl.items()}
    pr("\nplaces of the nonrobust tasks (robust tasks scoring at least as high, of %d); * = caught at the FA70 threshold" % (y == 0).sum())
    pr("  %-14s %s" % ("task", " | ".join("%-22s" % k[:22] for k in show)))
    for i in np.flatnonzero(y == 1):
        pr("  %-14s %s" % (ids[i][:14], " | ".join("%-22s" % ("%d%s" % (pl[k][i], "*" if pl[k][i] <= thr70[k] else "")) for k in show)))
    # how often the primary's parts choose each feature over the folds
    fr = Counter(); nb = len(inf)
    for b, d in inf.items():
        for f in d.get("A all .20", {}).get("sel", []):
            fr[f] += 1
    res["freq_A_all_20"] = [[names[f], n_] for f, n_ in fr.most_common(30)]
    pr("\nA all .20: features chosen most often over the %d folds: %s" % (nb, "; ".join("%s %d" % (names[f], n_) for f, n_ in fr.most_common(15))))
    sz = [len(d.get("A all .20", {}).get("sel", [])) for d in inf.values()]; pr("  size of the chosen set: median %d, range %d-%d" % (np.median(sz), min(sz), max(sz)))
    # Andrey's combinations (method C) over the folds: the triple, the single and pair additions accepted by the held-out criterion
    res["combos"] = {}
    for k in [p for p in pn if p.startswith("C ") and " + " not in p]:
        tr = [d[k]["trace"] for d in inf.values() if k in d]
        if not tr:
            continue
        npair = np.array([sum("pair" in st for st in t_) for t_ in tr]); nsing = np.array([sum("add" in st for st in t_) for t_ in tr])
        ndrop = np.array([len(t_[-1].get("dropped", [])) for t_ in tr]); size = np.array([len(d[k]["sel"]) for d in inf.values() if k in d])
        res["combos"][k] = dict(folds=len(tr), pairs_mean=float(npair.mean()), share_with_pair=float((npair > 0).mean()), singles_mean=float(nsing.mean()),
                                dropped_mean=float(ndrop.mean()), size_median=float(np.median(size)), auc=float(A[pn.index(k)]))
        pr("combinations %s over %d folds: triple of the top 12 (220 triples), then per round the best of ~48 singles and ~1100 pairs of the rest; "
           "pairs accepted %.2f per fold (in %.0f%% of folds), singles %.2f, dropped by the cleaning %.2f; set size median %d; nested AUC %.3f" % (
               k, len(tr), npair.mean(), 100 * (npair > 0).mean(), nsing.mean(), ndrop.mean(), np.median(size), A[pn.index(k)]))
    # all tasks: the chosen sets and contributions (selection saw every label)
    fp = os.path.join(out, "full_%s.pkl" % t)
    if os.path.exists(fp):
        r, fi = pickle.load(open(fp, "rb")); res["full"] = {}
        pr("\n== all tasks (the selection saw every label): chosen sets, each feature's AUC on the four networks (+pp), contribution to the set ==")
        for k in [x for x in ("A all .20", "C all .20", "A own .10c20", "A all .10") if x in fi]:
            sel, sg = fi[k]["sel"], fi[k]["sign"]; Mt = w["W"][t][0]; s0 = (np.array(sg)[:, None] * Mt[sel]).sum(0)
            a0 = P.auc_src(s0[None], lab, y[lab], src[lab])[0]; rows = []
            for j, (f, g) in enumerate(zip(sel, sg)):
                rest = [q for q in range(len(sel)) if q != j]
                a1 = P.auc_src((np.array(sg)[rest, None] * Mt[np.array(sel)[rest]]).sum(0)[None], lab, y[lab], src[lab])[0] if rest else 0.5
                au = {}
                for m in Q.NETS:
                    ym = Q.lab_of(w, m, "0.20"); lm = np.flatnonzero(ym >= 0)
                    au[m] = float(P.auc_src((g * w["W"][m][0][f])[None], lm, ym[lm], src[lm])[0]) if w["W"][m][1][f] else np.nan
                rows.append(dict(name=names[f], sign=g, auc=au, contrib=float(a0 - a1)))
            res["full"][k] = dict(auc=float(a0), rows=rows, trace=[{kk: ([names[i] for i in vv] if isinstance(vv, list) else names[vv] if kk == "add" else vv)
                                                                    for kk, vv in st.items()} for st in fi[k]["trace"]])
            pr("\n  %s: %d features, AUC of the sum on all %s tasks %.3f (+%.0f pp)" % (k, len(sel), t, a0, 100 * (a0 - 0.5)))
            pr("    %-44s %4s | %s | contribution" % ("feature", "sign", " ".join("%-8s" % m for m in Q.NETS)))
            for rw in rows:
                pr("    %-44s %+4d | %s | %+5.1f pp" % (rw["name"][:44], rw["sign"], " ".join("%+6.0f  " % (100 * (rw["auc"][m] - 0.5)) if np.isfinite(rw["auc"][m]) else "   -    " for m in Q.NETS), 100 * rw["contrib"]))
            if k.startswith("A"):
                pr("    trace (Andrey's steps: up to the k-th of the pool, kept / dropped, criterion):")
                for st in res["full"][k]["trace"]:
                    pr("      up to %2d: kept %d, dropped %s; criterion %.3f" % (st["upto"], len(st["kept"]), ", ".join(st["dropped"]) or "-", st["crit"]))
        if "R4 10" in fi:
            top, cf = fi["R4 10"]["top"], np.array(fi["R4 10"]["coef"]); o = np.argsort(-np.abs(cf)); rows = []
            for j in o[:20]:
                f = top[j]; au = {}
                for m in Q.NETS:
                    ym = Q.lab_of(w, m, "0.20"); lm = np.flatnonzero(ym >= 0)
                    au[m] = float(P.auc_src((np.sign(cf[j]) * w["W"][m][0][f])[None], lm, ym[lm], src[lm])[0]) if w["W"][m][1][f] else np.nan
                rows.append(dict(name=names[f], coef=float(cf[j]), auc=au))
            res["full"]["R4 10"] = dict(rows=rows)
            pr("\n  R4 10 (ridge on 1 - org_score_0.20, all four networks, 50 inputs): the 20 largest weights; AUC of the input on each network in the weight's direction, +pp")
            for rw in rows:
                pr("    %-44s %+.3f | %s" % (rw["name"][:44], rw["coef"], " ".join("%+6.0f  " % (100 * (rw["auc"][m] - 0.5)) if np.isfinite(rw["auc"][m]) else "   -    " for m in Q.NETS)))
    # pp tables (screen)
    sp_ = os.path.join(out, "screen_%s.json" % t)
    if os.path.exists(sp_):
        sc = json.load(open(sp_, encoding="utf-8")); res["screen"] = {k: {kk: v for kk, v in d.items() if kk != "top"} for k, d in sc["lens"].items()}
        pr("\n== single features, %d thirds: the sign read on the 2/3, AUC on the third, mean over the splits (null: %d permutations) ==" % (sc["n_split"], sc["n_null"]))
        for k, d in sc["lens"].items():
            pr("  sign from %s: %s" % ({"own": "the target's 2/3", "all": "all four networks' 2/3"}[k], "; ".join(
                ">= +%d pp: %d (null %g, 95%% %g; p %.2f)" % (q, d["counts"][j], d["null_med"][j], d["null_95"][j], d["p"][j]) for j, q in enumerate(sc["pp"]))))
            pr("    of the 30 best of the 2/3, reaching +N pp on the third: %s" % "; ".join(
                "+%d: %.1f (null %.1f; p %.2f)" % (q, d["top30"][j], d["top30_null_med"][j], d["top30_p"][j]) for j, q in enumerate(sc["pp"])))
            pr("    best single on the null: median %.3f, 95%% %.3f; top on the real labels: %s" % (*d["best_null"], "; ".join(
                "%s %.3f" % (x["name"], x["third"]) for x in d["top"][:8])))
        res["screen_top"] = {k: d["top"][:25] for k, d in sc["lens"].items()}
    # label versions (Olmo)
    if versions and t == "olmo":
        res["versions"] = {}
        for v in ("strict", "3b6d"):
            wv = Q.world(t, v); dv = Q.cdir(out, wv, "loo")
            if not glob.glob(os.path.join(dv, "*.pkl")):
                continue
            nv, fv, _ = Q.loo_scores(wv, dv); yv = wv["yt"]["0.20"]; Av, Lv = L.metrics(fv, yv, src); lv = np.flatnonzero(yv >= 0)
            Bv, _ = boot(fv, yv, src, lv); res["versions"][v] = {}
            for i, k in enumerate(nv):
                res["versions"][v][k] = [float(Av[i]), *map(float, S.ci(Bv[:, i])), float(Lv[i]), int(X.fa70(fv[i][lv], yv[lv]))]
            pr("\nlabel version %s (%d nonrobust): %s" % (v, (yv == 1).sum(), "; ".join("%s %.3f [%.3f; %.3f] %+.1f%% %d" % (k, *res["versions"][v][k]) for k in nv)))
    json.dump(res, open(os.path.join(out, "report_%s.json" % t), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    chart(t, out, res)


def chart(t, out, res, keys=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 6.6), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.3), facecolor=SURF)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.86, bottom=0.12)
    for a in (a1, a2):
        a.set_facecolor(SURF); a.grid(True, color=GRID, lw=1); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    M = res["models"]; refs = [k for k in Q.REFS[t] + ["srclen"] if k in M]
    srch = [k for k in M if "null" in k and False]
    cand = [k for k in M if k not in refs and not k.startswith("cur") and "fix" not in k and k != "chosen in the fold"]
    top = sorted(cand, key=lambda k: -M[k]["auc"])[:8]
    keys = keys or list(dict.fromkeys(refs + ["chosen in the fold", Q.PRIMARY] + top))
    keys = [k for k in keys if k in M]
    yy = np.arange(len(keys))[::-1]
    for yv, k in zip(yy, keys):
        r = M[k]; col = INK2 if k in refs else ORANGE if k == "chosen in the fold" else BLUE
        a1.plot(r["ci"], [yv, yv], color=col, lw=2); a1.scatter([r["auc"]], [yv], s=40, color=col, zorder=3)
        if "null" in r:
            a1.scatter([r["null"][1]], [yv], marker="|", s=120, color=NULL, zorder=2)
    a1.axvline(M[res["ref"]]["auc"], color=INK2, lw=1, ls="--")
    a1.set_yticks(yy); a1.set_yticklabels([k.replace("chosen in the fold", "поиск, выбранный в шаге") for k in keys], fontsize=8.5)
    a1.set_xlim(0.2, 1.0); a1.tick_params(axis="y", length=0); a1.grid(False, axis="y")
    a1.set_xlabel("AUC на 0.20 v2, вложенный leave-one-out, 95%; серая черта — 95% нуля этого конвейера")
    a1.set_title("Конвейеры: серые — текущие и эталоны, синие — поиск", loc="left", fontsize=11, color=INK)
    g = res.get("grid_null")
    if g:
        a2.hist(g["null_max"], bins=12, color=NULL, label="лучший из сетки на шуме")
        a2.hist(g["primary"], bins=12, color=BLUE, alpha=0.5, label="главный конвейер на шуме")
        a2.axvline(g["real_max"], color=ORANGE, lw=2, label="лучший из сетки, настоящие метки")
        a2.axvline(M[Q.PRIMARY]["auc"], color=BLUE, lw=2, label="главный, настоящие метки")
        a2.set_xlabel("AUC (leave-one-out)"); a2.set_ylabel("перестановок")
        a2.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)
        a2.set_title("Нуль всего поиска: %d перестановок" % g["n"], loc="left", fontsize=11, color=INK)
    fig.suptitle({"olmo": "Эксп. 37: Olmo — пересборка", "skywork": "Эксп. 38: Skywork — модель с нуля", "qwen": "Эксп. 39: Qwen — есть ли смысл в переделке",
                  "deepseek": "Эксп. 40: DeepSeek — тот же поиск"}[t], x=0.02, ha="left", y=0.965, fontsize=13, color=INK)
    fig.savefig(os.path.join(out, "report_%s.png" % t), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
