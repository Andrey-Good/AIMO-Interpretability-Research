"""Exp 21: features that point the same way on several models (wave 3 of PLAN-19-waves.md, 'сводка по моделям').
For every feature present in all given models: source-controlled AUC per model (screen19.Screen.auc_s; nonrobust + band vs
robust, and nonrobust only), z per model = (AUC - 0.5) / sd of the AUC over label permutations inside each source, Stouffer
Z = sum z / sqrt(number of models) - a feature that helps on one model and hurts on another cancels out.
Null: labels permuted inside each source of every model independently (n_perm copies); the largest |Z| over all features of each
copy -> p_global of the real features (so the search over ~2600 features is paid for).
usage: meta21.py <out.json> <n_perm> <name>=<tab_dir>,<labels.csv>,<org.csv> [<name>=...]"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen19 as S19


def model_z(tab, lab, org, n_perm, seed):
    ids, cols, fam, data = S19.load_tables(tab); hard, soft, orgl = S19.labels(lab, org, ids)
    src = np.array([t.startswith("text_") for t in ids]).astype(int)
    sc = S19.Screen(hard, soft, orgl, data["loglen"], n_perm, src, seed=seed); nr, rb, bd = hard == 1, hard == 0, hard == -1
    out = {}
    for c in cols:
        f = data[c]
        if np.isfinite(f).mean() < 0.7 or np.nanstd(f) == 0:
            continue
        r = {}
        for tag, pos in (("nrb", nr | bd), ("nr", nr)):
            a = sc.auc_s(f, pos, rb); sd = np.nanstd(a[1:])
            r[tag] = (a, (a - 0.5) / sd if sd > 0 else np.full(len(a), np.nan))
        out[c] = r
    return out, dict(zip(cols, fam)), int(nr.sum()), int(bd.sum())


def main(out, n_perm, *specs):
    t0 = time.time(); n_perm = int(n_perm); models = {}
    for k, sp in enumerate(specs):
        name, rest = sp.split("="); tab, lab, org = rest.split(",")
        models[name] = model_z(tab, lab, org, n_perm, seed=100 + k); print(name, "done: %d features, %d nonrobust, %d band  %.0fs" % (len(models[name][0]), models[name][2], models[name][3], time.time() - t0), flush=True)
    common = sorted(set.intersection(*[set(m[0]) for m in models.values()])); fam = next(iter(models.values()))[1]
    res = {"models": {k: dict(nonrobust=v[2], band=v[3]) for k, v in models.items()}, "n_common": len(common)}
    for tag in ("nrb", "nr"):
        Z = np.vstack([sum(models[m][0][c][tag][1] for m in models) / np.sqrt(len(models)) for c in common])   # features x (1 + n_perm)
        gmax = np.nanmax(np.abs(Z[:, 1:]), 0)
        order = np.argsort(-np.abs(np.nan_to_num(Z[:, 0])))
        top = []
        for j in order[:25]:
            c = common[j]
            top.append(dict(feature=c, family=fam.get(c, ""), Z=round(float(Z[j, 0]), 2), p_global=float((1 + (gmax >= abs(Z[j, 0])).sum()) / (1 + n_perm)),
                            auc={m: round(float(models[m][0][c][tag][0][0]), 3) for m in models}))
        res[tag] = top
        print("\n%s: top features by Stouffer Z over %s (p_global over %d features)" % (tag, list(models), len(common)))
        for t in top[:15]:
            print("  %-34s %-34s Z %+5.2f p_glob %.3f  %s" % (t["feature"][:34], t["family"][:34], t["Z"], t["p_global"], t["auc"]), flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:])
