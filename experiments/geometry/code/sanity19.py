"""Exp 19, wave 0: label-free checks of another model's last-layer path, side by side with DeepSeek (as exp 00 and the
27.10 projection check). No labels used.
- order matters: slow share at 256-token blocks, real against token-shuffled path (A36_R_w256, f209_real vs f209_shuf0);
- memory: MSD plateau lag (A36_mem_q90), step cosine (A36_stepcos_s1);
- R8 of the 256-d projection against full dimension and against raw (not z-scored) states (fx_R);
- R8 noise: spread over the 8 block offsets against length; R8 against length;
- massive tokens: share of generated tokens dropped by keep36;
- logits: top-1 = written next token, mean entropy (from the t-files).
usage: sanity19.py <tab_dir> <geom_dir> <logits_dir> <out.json>"""
import csv, glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

DS_TAB = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-tab")


def table(path):
    return {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def col(T, k, ids):
    return np.array([float(T[t][k]) if T[t].get(k, "") not in ("", "nan") else np.nan for t in ids])


def side(tab):
    R = table(os.path.join(tab, "f209_real.csv")); S = table(os.path.join(tab, "f209_shuf0.csv")); B = table(os.path.join(tab, "f12b.csv"))
    ids = sorted(R); out = {}
    q = lambda x: [round(float(v), 3) for v in np.nanpercentile(x, [10, 50, 90])]
    out["R_w256_real_over_shuffled_p10_50_90"] = q(col(R, "A36_R_w256", ids) / col(S, "A36_R_w256", ids))
    out["R8_p10_50_90"] = q(col(R, "A36_R_w8", ids)); out["mem_q90_p10_50_90"] = q(col(R, "A36_mem_q90", ids))
    out["stepcos_s1_p10_50_90"] = q(col(R, "A36_stepcos_s1", ids))
    L = col(R, "loglen", ids); off = np.stack([col(B, "R8_off%d" % s, ids) for s in range(8)], 1)
    out["rho_R8_length"] = round(float(spearmanr(col(R, "A36_R_w8", ids), L).statistic), 3)
    sd = off.std(1); out["R8_offset_sd_by_length"] = {lab: round(float(np.median(sd[m])), 4) for lab, m in
                                                      (("< 4k", L < np.log(4000)), ("4k-12k", (L >= np.log(4000)) & (L < np.log(12000))), (">= 12k", L >= np.log(12000))) if m.any()}
    return out


def main(tab, gdir, tdir, out):
    res = {"other": side(tab), "deepseek": side(DS_TAB)}
    X = table(os.path.join(tab, "fx_R.csv")); ids = sorted(X)
    a, b, c = col(X, "R8_proj", ids), col(X, "R8_full", ids), col(X, "R8_raw", ids)
    res["other"]["R8_proj_vs_full"] = dict(pearson=round(float(np.corrcoef(a, b)[0, 1]), 4), median_rel_diff=round(float(np.median(a / b - 1)), 4))
    res["other"]["R8_proj_vs_raw_spearman"] = round(float(spearmanr(a, c).statistic), 3)
    drop, hit, ent = [], [], []
    for g in sorted(glob.glob(os.path.join(gdir, "g*.npz"))):
        z = np.load(g); drop.append(1 - z["keep36"].mean())
        t = np.load(os.path.join(tdir, "t" + os.path.basename(g)[1:])); nxt = np.r_[t["token_roles"][1:] == 1, False]
        hit.append((t["top20_token_ids"][nxt][:, 0] == t["input_ids"][1:][nxt[:-1]]).mean()); ent.append(np.nanmean(t["ent_full"][nxt].astype(float)))
    res["other"]["dropped_token_share_p50_max"] = [round(float(np.median(drop)), 5), round(float(np.max(drop)), 5)]
    res["other"]["logits_top1_is_written_p10_50_90"] = [round(float(v), 3) for v in np.percentile(hit, [10, 50, 90])]
    res["other"]["entropy_mean_p10_50_90"] = [round(float(v), 3) for v in np.percentile(ent, [10, 50, 90])]
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
