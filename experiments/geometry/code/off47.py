"""Exp 47: the columns on the organizers' train-main-v2 labels of our networks (A:/Datasets/AIMO/official-labels/train_main_v2_mapped.csv,
nonrobust = is_robust False; qwen 12 rows / 4 N, skywork 12 / 3, olmo 9 / 2, deepseek 10 / 3; all among our 209 tasks).
The sign of every column is fixed beforehand on OUR .20 org v2 labels of the same network (all labelled tasks; the official labels are
never used to choose anything); AUC by rank inside the network, and pooled over the within-network pairs of the four networks.
Base = the final exp 41 model's in-sample P (final_predictions.csv, trained on our labels; optimistic for our labels, not for these);
'+col' = z(P) + z(signed column) (z over the network's 209 tasks, missing = 0).
usage: off47.py [csv name in <net>-pert, default pert47.csv] [columns regex]"""
import os, sys, re, csv, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval47 as EV
B = r"A:\Datasets\AIMO\lastlayer"; OFF = r"A:\Datasets\AIMO\official-labels\train_main_v2_mapped.csv"
MID = {"qwen": "Qwen/Qwen3.5-4B", "skywork": "Skywork/Skywork-OR1-Math-7B", "olmo": "allenai/Olmo-3-7B-Think",
       "deepseek": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}
VER = {"deepseek": "DeepSeek ours v2", "qwen": "Qwen .20", "olmo": "fix + L.10", "skywork": "L3 .20"}
PRED = os.path.join(HERE, "..", "final-models", "final_predictions.csv")


def auc_pairs(s, y):
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return 0.0, 0.0
    return float((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()), float(len(p) * len(n))


def main(name="pert47.csv", pat=r"^p47_(tm|diff_kl|diff_hid|cont_kl|cont_hid|null_kl|null_hid)_k(512|2048|4096)$"):
    off = [r for r in csv.DictReader(open(OFF, encoding="utf-8")) if r["is_robust"] in ("True", "False")]
    pred = {}
    for r in csv.DictReader(open(PRED, encoding="utf-8")):
        if r["version"] == VER[r["network"]]:
            pred[(r["network"], r["task_id"])] = float(r["p_nonrobust_in_sample"])
    res = {}; pool = {}
    for net in MID:
        f = os.path.join(B, net + "-pert", name)
        if not os.path.exists(f):
            continue
        W = EV.world(net); ids = list(W["ids"]); os.environ["EVAL47_CSV"] = f; cols, pos = EV.load(net)
        rows = [r for r in off if r["model_id"] == MID[net] and r["task_id"] in ids]
        oi = np.array([ids.index(r["task_id"]) for r in rows]); yo = np.array([r["is_robust"] == "False" for r in rows], int)
        y20 = W["y20"]; lab = np.flatnonzero(y20 >= 0)
        base = np.array([pred[(net, i)] for i in ids]); zb = (base - base.mean()) / base.std()
        a, b = auc_pairs(zb[oi], yo); res.setdefault("base", {})[net] = a / b; pool.setdefault("base", [0, 0]); pool["base"][0] += a; pool["base"][1] += b
        for c in cols:
            if not re.search(pat, c):
                continue
            x = np.array([float(pos[i][c]) if i in pos and pos[i][c] not in ("", "nan") else np.nan for i in ids])
            fin = np.isfinite(x)
            if fin.sum() < 20:
                continue
            l = lab[fin[lab]]; a20, b20 = auc_pairs(x[l], y20[l]); sg = 1.0 if b20 == 0 or a20 / b20 >= 0.5 else -1.0
            z = np.where(fin, (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12) * sg, 0.0)
            for key, s in ((c, z), (c + " +base", zb + z)):
                a, b = auc_pairs(s[oi], yo)
                res.setdefault(key, {})[net] = a / b if b else float("nan")
                pool.setdefault(key, [0, 0]); pool[key][0] += a; pool[key][1] += b
            res[c]["sign_" + net] = sg
    print("%-34s %7s %7s %7s %7s %7s" % ("column (AUC on train-main-v2)", "qwen", "skywork", "olmo", "deepseek", "pooled"))
    for k in res:
        print("%-34s %s %7.3f" % (k[:34], " ".join("%7.3f" % res[k].get(n, np.nan) for n in MID), pool[k][0] / pool[k][1] if pool[k][1] else np.nan))
    out = os.path.join(EV.EXP, "off47_%s.json" % name.replace(".csv", ""))
    json.dump({"auc": res, "pooled": {k: v[0] / v[1] for k, v in pool.items() if v[1]}}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
