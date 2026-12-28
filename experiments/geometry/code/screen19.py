"""Exp 19, wave 1: every single feature of another model against its labels, by family, with a permutation null.
Per feature (finite values only):
  auc_nrb  - nonrobust + band against robust (more positives than nonrobust alone);
  auc_nr   - nonrobust against robust;
  rho      - Spearman with the soft target 1 - robust_score over all tasks;
  rho_len  - the same after removing a linear fit on rank(length) from rank(feature) (as harness12.single);
  auc_org  - organizer-style labels at threshold 0.10 (nonrobust against 'no errors at all'; excluded tasks left out);
  ds_*     - the same feature on DeepSeek (same code), to see whether the direction agrees.
  *_sl     - the same, the feature's rank first freed from a linear fit on rank(length) (length is a known confound).
  *_s      - controlled for the task source (ids text_* vs src_*): AUC over pairs of tasks from the same source only, Spearman of
             ranks centred inside each source. Added after the first look at Qwen (28.10): all 7 band tasks of Qwen are text_
             tasks (35 of 207), whose paths differ strongly (MSD at lag 128 tells text_ from src_ with AUC 0.89), so the plain
             nr+band AUC mostly finds the source. DeepSeek's R8 keeps its AUC inside each source (0.82 / 0.79); its length does not.
Family null: the task labels are permuted jointly (hard, soft, organizer) 2000 times inside each source; for each family the largest
|auc_nrb - 0.5| and |rho| over its features is compared with the real largest -> p_family (and over all features -> p_global).
Rule written before the run (PLAN-19-waves.md), applied to the source-controlled measures (stricter; reason above): a family is
alive if p_family < 0.10 for auc_nrb_s or rho_s and its best feature points the same way as on DeepSeek (when DeepSeek had
|auc_nrb_s - 0.5| >= 0.1, resp. |rho_s| >= 0.1, for it).
usage: screen19.py <tab_dir> <labels.csv> <org.csv> <out_prefix> [n_perm=2000]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import csv, glob, json, re, sys, time
import numpy as np
from scipy.stats import rankdata

DS_TAB = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-tab")
DS_LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "labels", "01-multi-model-20261028", "ours", "labels-deepseek.csv")
DS_ORG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "labels", "01-multi-model-20261028", "org-style", "org-deepseek.csv")
FILES = {"f209_real": None, "f04": "04 части R8, кластеры медл. пути", "f05": "05 форма медленного пути", "f07": "07 предложения/абзацы",
         "f08": "08 лексика, скачки, черновик, начало", "f10": "10 медл. оси, кандидаты, неуверенность", "f12": "12 мусорные токены",
         "f12b": "12б без знаков", "f13": "13 фазы вокруг ответа", "f14_L36": "14 кучки и переходы", "f14_sent": "14 кучки по предложениям",
         "f14_static": "14 кучки без времени", "f14_graph": "14 граф рассуждения", "f16": "16 R8 по кучкам, без длины",
         "f16_noop": "16 ширина без знаков", "fx_text": "текст условия и ответа", "fx_logits": "логиты (полный словарь)",
         "fx_R": "R8 полная размерность / сырой"}
SKIP = re.compile(r"^(task_id|i|seconds|n_win|found|think_tok|n_tok)$|_sur$")      # pure surrogate columns are controls, as in 14-17 (search, not match)


def fam_of(table, col):
    if table != "f209_real":
        return FILES[table]
    for pre, name in (("A36_", "01A память пути (R_w, MSD)"), ("B36_", "01B форма облака"), ("Cp36_", "01C повторяемость RQA"),
                      ("C36_", "01C повторяемость RQA"), ("Dp36_", "01D приближение к ответу"), ("D36_", "01D приближение к ответу")):
        if col.startswith(pre):
            return name
    return "длины" if col in ("loglen", "logprompt") else None


def load_tables(tab, ids=None):
    cols, fam, data = [], [], {}
    for path in sorted(glob.glob(os.path.join(tab, "*.csv"))):
        table = os.path.basename(path)[:-4]
        if table not in FILES:
            continue
        rows = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
        if ids is None:
            ids = sorted(rows)
        for c in next(iter(rows.values())):
            if SKIP.search(c) or c in data:
                continue
            f = fam_of(table, c)
            if f is None:
                continue
            v = np.array([float(rows[t][c]) if t in rows and rows[t][c] not in ("", "nan", "None", "inf", "-inf") else np.nan for t in ids])
            data[c] = v; cols.append(c); fam.append(f)
    return ids, cols, fam, data


def labels(path, org_path, ids):
    L = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    O = {r["task_id"]: r for r in csv.DictReader(open(org_path, encoding="utf-8"))}
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[L[t]["hard_label"]] for t in ids])
    soft = np.array([1 - float(L[t]["robust_score"]) for t in ids])
    org = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[t]["org_hard_0.10"]] for t in ids])
    return hard, soft, org


class Screen:
    """vectorised AUC / Spearman over many permutations of the task labels"""

    def __init__(self, hard, soft, org, loglen, n_perm, strata, seed=0):
        n = len(hard); rng = np.random.default_rng(seed); self.strata = strata
        rows = [np.arange(n)]                                                                   # row 0 = real labels
        for _ in range(n_perm):                                                                 # permutations inside each source
            pm = np.arange(n)
            for g in np.unique(strata):
                ix = np.where(strata == g)[0]; pm[ix] = rng.permutation(ix)
            rows.append(pm)
        self.P = np.vstack(rows)
        self.hard, self.soft, self.org, self.loglen = hard, soft, org, loglen
        self.sr = rankdata(soft)

    @staticmethod
    def _auc_sub(rk, Y, N, n1, n0):
        """AUC of each permutation row: rank inside that row's labelled subset (pos | neg) = how many subset members have a
        smaller global rank, ties averaged; the global ranks are fixed, only the labels move"""
        order = np.argsort(rk, kind="mergesort"); rs = rk[order]
        S = (Y | N)[:, order].astype(np.int32); cs = np.cumsum(S, 1)
        grp_end = np.r_[np.nonzero(np.diff(rs))[0], len(rs) - 1]; gid = np.repeat(np.arange(len(grp_end)), np.diff(np.r_[-1, grp_end]))
        cnt_end = cs[:, grp_end]; cnt_start = np.c_[np.zeros((len(cs), 1), np.int32), cnt_end[:, :-1]]
        avg = (cnt_start + 1 + cnt_end) / 2.0                         # average subset rank of each tie group
        rsub = avg[:, gid]                                          # per sorted position
        Ys = Y[:, order]
        with np.errstate(invalid="ignore", divide="ignore"):
            return ((rsub * Ys).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)

    def rho(self, f, resid_len=False, by_source=False):
        m = np.isfinite(f)
        if m.sum() < 20 or np.nanstd(f) == 0:
            return np.full(len(self.P), np.nan)
        rf = rankdata(f[m]).astype(float)
        if resid_len:
            rl = rankdata(self.loglen[m]); c = np.polyfit(rl, rf, 1); rf = rf - np.polyval(c, rl)
        S = self.sr[self.P][:, m]
        if by_source:                                   # centre both rank vectors inside each source
            st = self.strata[m]
            for g in np.unique(st):
                k = st == g; rf[k] -= rf[k].mean(); S[:, k] -= S[:, k].mean(1, keepdims=True)
        else:
            rf = rf - rf.mean(); S = S - S.mean(1, keepdims=True)
        return (S @ rf) / (np.sqrt((S ** 2).sum(1)) * np.sqrt((rf ** 2).sum()) + 1e-12)

    def auc_s(self, f, pos, neg):
        """AUC over pairs of tasks from the same source: sum over sources of AUC_g x pairs_g / all such pairs.
        The permutations stay inside each source, so a task of source g always carries a label of source g."""
        num = np.zeros(len(self.P)); den = np.zeros(len(self.P))
        rk, Y, N, _, _ = self._prep(f, pos, neg)
        for g in np.unique(self.strata):
            sg = (self.strata == g)[None, :]; Yg, Ng = Y & sg, N & sg
            n1, n0 = Yg.sum(1), Ng.sum(1); a = self._auc_sub(rk, Yg, Ng, n1, n0); pr = n1 * n0
            ok = np.isfinite(a) & (pr > 0); num[ok] += (a * pr)[ok]; den[ok] += pr[ok]
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den

    def all(self, f):
        nr, rb, bd = self.hard == 1, self.hard == 0, self.hard == -1
        return dict(auc_nrb=self._auc_sub(*self._prep(f, nr | bd, rb)), auc_nr=self._auc_sub(*self._prep(f, nr, rb)),
                    rho=self.rho(f), rho_len=self.rho(f, True), auc_org=self._auc_sub(*self._prep(f, self.org == 1, self.org == 0)),
                    auc_nrb_s=self.auc_s(f, nr | bd, rb), auc_nr_s=self.auc_s(f, nr, rb), rho_s=self.rho(f, by_source=True),
                    rho_len_s=self.rho(f, True, True), auc_nrb_sl=self.auc_s(self.len_free(f), nr | bd, rb),
                    auc_nr_sl=self.auc_s(self.len_free(f), nr, rb))

    def len_free(self, f):
        """rank of f minus a linear fit on rank(length), finite tasks only"""
        m = np.isfinite(f); out = np.full(len(f), np.nan)
        if m.sum() < 20 or np.nanstd(f) == 0:
            return out
        rf = rankdata(f[m]).astype(float); rl = rankdata(self.loglen[m])
        if abs(np.corrcoef(rf, rl)[0, 1]) > 0.99:              # the length itself (or a copy of it): nothing left
            return out
        c = np.polyfit(rl, rf, 1); out[m] = rf - np.polyval(c, rl)
        return out

    def _prep(self, f, pos, neg):
        m = np.isfinite(f); rk = np.zeros(len(f)); rk[m] = rankdata(f[m])
        Y = pos[self.P] & m; N = neg[self.P] & m
        return rk, Y, N, Y.sum(1), N.sum(1)


def main(tab, lab_csv, org_csv, out, n_perm="2000"):
    t0 = time.time(); n_perm = int(n_perm)
    ids, cols, fam, data = load_tables(tab)
    hard, soft, org = labels(lab_csv, org_csv, ids)
    keep = [c for c in cols if np.isfinite(data[c]).mean() >= 0.7 and np.nanstd(data[c]) > 0]
    fam = {c: f for c, f in zip(cols, fam)}; cols = keep
    loglen = data["loglen"]; src = np.array([t.startswith("text_") for t in ids]).astype(int)
    S = Screen(hard, soft, org, loglen, n_perm, src)
    # DeepSeek: same columns from its tables (same code), real labels only
    dids, dcols, dfam, ddata = load_tables(DS_TAB)
    dh, ds_, do = labels(DS_LAB, DS_ORG, dids)
    D = Screen(dh, ds_, do, ddata["loglen"], 0, np.array([t.startswith("text_") for t in dids]).astype(int))
    print("%d tasks, %d features in %d families; DeepSeek has %d of them  %.0fs" % (len(ids), len(cols), len(set(fam[c] for c in cols)),
          sum(c in ddata for c in cols), time.time() - t0), flush=True)
    res, perm = {}, {}
    for k, c in enumerate(cols):
        a = S.all(data[c]); perm[c] = a
        r = {m: float(v[0]) for m, v in a.items()}; r["family"] = fam[c]; r["nan_share"] = float(np.isnan(data[c]).mean())
        if c in ddata and np.isfinite(ddata[c]).mean() >= 0.7:
            for m, v in D.all(ddata[c]).items():
                r["ds_" + m] = float(v[0])
        res[c] = r
        if k % 300 == 0:
            print("%d/%d features %.0fs" % (k, len(cols), time.time() - t0), flush=True)
    fams = sorted(set(fam[c] for c in cols)); summary = {}
    stat = lambda m, v: np.abs(v - 0.5) if m.startswith("auc") else np.abs(v)
    glob_max = {m: np.nanmax(np.vstack([stat(m, perm[c][m]) for c in cols]), 0) for m in ("auc_nrb", "rho", "auc_nrb_s", "rho_s")}
    for f in fams:
        cs = [c for c in cols if fam[c] == f]; s = {"n_features": len(cs)}
        for m in ("auc_nrb_s", "rho_s", "auc_nr_s", "rho_len_s", "auc_nrb_sl", "auc_nr_sl", "auc_nrb", "rho", "auc_nr", "rho_len", "auc_org"):
            M = np.vstack([stat(m, perm[c][m]) for c in cs])
            if np.isnan(M[:, 0]).all():                   # e.g. length-free measures of the length family itself
                s[m] = dict(best=cs[0], value=float("nan"), p_family=1.0, ds=float("nan"), p_global=1.0); continue
            mx = np.nanmax(np.nan_to_num(M, nan=-1.0), 0)
            best = cs[int(np.nanargmax(M[:, 0]))]
            s[m] = dict(best=best, value=round(res[best][m], 3), p_family=float((1 + (mx[1:] >= mx[0]).sum()) / n_perm),
                        ds=round(res[best].get("ds_" + m, np.nan), 3))
            if m in glob_max:
                s[m]["p_global"] = float((1 + (glob_max[m][1:] >= mx[0]).sum()) / n_perm)
        b = s["auc_nrb_s"]; ds = res[b["best"]].get("ds_auc_nrb_s", np.nan)
        same_dir = (not np.isfinite(ds)) or abs(ds - 0.5) < 0.1 or np.sign(ds - 0.5) == np.sign(res[b["best"]]["auc_nrb_s"] - 0.5)
        br = s["rho_s"]; dr = res[br["best"]].get("ds_rho_s", np.nan)
        same_dir_r = (not np.isfinite(dr)) or abs(dr) < 0.1 or np.sign(dr) == np.sign(res[br["best"]]["rho_s"])
        s["alive"] = bool((b["p_family"] < 0.10 and same_dir) or (br["p_family"] < 0.10 and same_dir_r))
        s["alive_length_free"] = bool(s["auc_nrb_sl"]["p_family"] < 0.10 or s["auc_nr_sl"]["p_family"] < 0.10)
        summary[f] = s
    json.dump(dict(n_tasks=len(ids), n_features=len(cols), n_perm=n_perm, families=summary), open(out + "_families.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False, default=float)
    keys = ["family", "nan_share", "auc_nrb_s", "auc_nr_s", "rho_s", "rho_len_s", "auc_nrb_sl", "auc_nr_sl", "auc_nrb", "auc_nr", "rho", "rho_len", "auc_org",
            "ds_auc_nrb_s", "ds_auc_nr_s", "ds_rho_s", "ds_auc_nrb_sl", "ds_auc_nr_sl", "ds_auc_nrb", "ds_auc_nr", "ds_rho", "ds_rho_len", "ds_auc_org"]
    with open(out + "_features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["feature"] + keys)
        for c in sorted(cols, key=lambda c: -abs(res[c]["auc_nrb_s"] - 0.5) if np.isfinite(res[c]["auc_nrb_s"]) else 0):
            w.writerow([c] + [res[c].get(k, "") if k == "family" else (round(res[c][k], 4) if k in res[c] and np.isfinite(res[c][k]) else "") for k in keys])
    print("\nsource-controlled (pairs / ranks inside text_ and src_):")
    print("%-40s %5s | %-34s %6s %6s %5s | %-34s %6s %6s %5s | alive" % ("family", "n", "best by auc_nrb_s", "value", "p_fam", "DS", "best by rho_s", "value", "p_fam", "DS"))
    for f in sorted(fams, key=lambda f: min(summary[f]["auc_nrb_s"]["p_family"], summary[f]["rho_s"]["p_family"])):
        s = summary[f]; a, r = s["auc_nrb_s"], s["rho_s"]
        print("%-40s %5d | %-34s %6.3f %6.3f %5.2f | %-34s %6.3f %6.3f %5.2f | %s" % (f[:40], s["n_features"], a["best"][:34], a["value"], a["p_family"], a["ds"],
              r["best"][:34], r["value"], r["p_family"], r["ds"], ("ALIVE" if s["alive"] else "") + (" +len-free" if s["alive_length_free"] else "")), flush=True)
    print("\nlength-free and source-controlled AUC (nonrobust only / nonrobust + band):")
    for f in sorted(fams, key=lambda f: summary[f]["auc_nr_sl"]["p_family"]):
        s = summary[f]
        print("%-40s | nr: %-30s %6.3f p %.3f DS %5.2f | nr+band: %-30s %6.3f p %.3f" % (f[:40], s["auc_nr_sl"]["best"][:30], s["auc_nr_sl"]["value"],
              s["auc_nr_sl"]["p_family"], s["auc_nr_sl"]["ds"], s["auc_nrb_sl"]["best"][:30], s["auc_nrb_sl"]["value"], s["auc_nrb_sl"]["p_family"]), flush=True)
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:])
