"""Exp 54, items 6-8: model types on [R8, moment], stability to block offsets, token-class map, random-removal control, transfer of
'without signs', dLL no-signs vs all tokens on O_0.10/0.20/0.30, and training on soft vs O_t labels. CPU only, cached features (f12, f12b, f10).
Protocol = exp 11/12b/15/24/29 (harness12.oof_many: 5-fold x 20 repetitions, folds random_state = repetition, stratified by robust/band/nonrobust,
depth-2 boosting main_model.PARAMS random_state 0, soft targets as two weighted copies, 8 block-border offsets averaged where the original did).
The MLP of exp 15 used torch (not installed here): replaced by a numpy replica (8 hidden ReLU, dropout 0.3, AdamW lr 1e-2 wd 1e-2, 300 full-batch steps,
mean of 10 seeds), so MLP numbers are a re-implementation, not bit-identical.
usage: models54.py <part: models|shifts|orgt> out.json"""
import warnings
from common54 import *
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- numpy MLP (replica of harness12._mlp)
def _mlp_np(Xtr, ytr, wtr, Xte, hidden=8, dropout=0.3, wd=1e-2, epochs=300, seeds=10):
    A, b = H._prep(Xtr, Xte)
    y = ytr.astype(float); w = wtr / wtr.mean(); n, d = A.shape; out = np.zeros(len(Xte))
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        k1 = 1 / np.sqrt(d); k2 = 1 / np.sqrt(hidden)
        W1 = rng.uniform(-k1, k1, (d, hidden)); b1 = rng.uniform(-k1, k1, hidden); W2 = rng.uniform(-k2, k2, hidden); b2 = rng.uniform(-k2, k2)
        params = [W1, b1, W2, np.array(b2)]; m_ = [np.zeros_like(p) for p in params]; v_ = [np.zeros_like(p) for p in params]
        lr, b1c, b2c, eps = 1e-2, 0.9, 0.999, 1e-8
        for t in range(1, epochs + 1):
            W1, b1, W2, b2 = params
            h = np.maximum(A @ W1 + b1, 0); mask = (rng.random(h.shape) > dropout) / (1 - dropout); hd = h * mask
            z = hd @ W2 + b2; p = 1 / (1 + np.exp(-z))
            dz = w * (p - y) / n                                   # d(mean w * BCE)/dz
            gW2 = hd.T @ dz; gb2 = dz.sum(); dh = np.outer(dz, W2) * mask * (h > 0)
            gW1 = A.T @ dh; gb1 = dh.sum(0)
            grads = [gW1, gb1, gW2, np.array(gb2)]
            for i, (p_, g) in enumerate(zip(params, grads)):
                p_ *= (1 - lr * wd)                                # decoupled weight decay (AdamW)
                m_[i] = b1c * m_[i] + (1 - b1c) * g; v_[i] = b2c * v_[i] + (1 - b2c) * g * g
                p_ -= lr * (m_[i] / (1 - b1c ** t)) / (np.sqrt(v_[i] / (1 - b2c ** t)) + eps)
            params = [W1, b1, W2, params[3]]
        W1, b1, W2, b2 = params
        out += 1 / (1 + np.exp(-(np.maximum(b @ W1 + b1, 0) @ W2 + b2))) / seeds
    return out


H._mlp = _mlp_np
MODELS = {"stumps": ("gb", {"max_depth": 1}), "gb2": ("gb", {}), "gb3": ("gb", {"max_depth": 3}),
          "tree2": ("tree", {"max_depth": 2}), "tree3": ("tree", {"max_depth": 3}),
          "lr": ("lr", {"C": 1.0}), "lr_inter": ("lr", {"C": 0.3, "inter": True}),
          "mlp": ("mlp", {"hidden": 8, "dropout": 0.3, "wd": 1e-2, "epochs": 300, "seeds": 10})}


def main(part, out):
    B0, S2, S1, R12 = setup(); zone = B0["R8"] > H.ZONE; mo = B0["moment"]; res = {}
    dump = lambda: json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)

    if part == "models":                                              # ------------- item 6
        L = S2["ours"]; use(B0, L)
        res["labels"] = "ours v2 soft; hard 12 nonrobust / 181 robust; false alarms at k=9 of 12 caught"
        for tag, key in (("R8 all tokens", "R8"), ("R8 without signs", "R8_noop")):
            Xo = {s: np.c_[R12["%s_off%d" % (key, s)], mo] for s in range(8)}
            r = {}
            for m, (mod, kw) in MODELS.items():
                if m == "mlp":
                    P = H.oof_many([Xo[0]], mod, 10, kw, jobs=1); p = P[0]; note = "offset 0, 10 reps, numpy replica"
                else:
                    P = H.oof_many([Xo[s] for s in range(8)], mod, 20, kw); p = np.mean(P, 0); note = "mean of 8 offsets, 20 reps"
                    r[m + " (offset 0 only)"] = dict(ll=round(ll_of(P[0], L), 4), **alarms70(P[0], L, zone))
                r[m] = dict(ll=round(ll_of(p, L), 4), **alarms70(p, L, zone), note=note)
                log(tag, m, r[m])
            res["models [%s, moment]" % tag] = r; dump()
        # shuffled moment: gb2, offset 0, 100 copies, 20 reps (exp 11)
        Xs = np.c_[R12["R8_off0"], mo]
        real = H.oof_many([Xs], "gb", 20)[0]; rr = alarms70(real, L, zone); rr["ll"] = round(ll_of(real, L), 4)
        rng = np.random.default_rng(1); perms = [rng.permutation(len(mo)) for _ in range(100)]
        Q = H.oof_many([np.c_[R12["R8_off0"], mo[pm]] for pm in perms], "gb", 20)
        q = [dict(ll=ll_of(p, L), FP=alarms70(p, L, zone)["FP"], auc_zone=alarms70(p, L, zone)["auc_zone"]) for p in Q]
        vals = lambda k: np.array([x[k] for x in q])
        res["shuffled moment, gb2 [R8, moment] offset 0, 100 copies"] = dict(
            real=rr, shuf_FP_min_median_max=[int(vals("FP").min()), float(np.median(vals("FP"))), int(vals("FP").max())],
            p_FP=round(float((1 + (vals("FP") <= rr["FP"]).sum()) / 101), 3), shuf_ll_median=round(float(np.median(vals("ll"))), 4), p_ll=round(float((1 + (vals("ll") <= rr["ll"]).sum()) / 101), 3),
            shuf_auc_zone_median=round(float(np.median(vals("auc_zone"))), 3), p_auc_zone=round(float((1 + (vals("auc_zone") >= rr["auc_zone"]).sum()) / 101), 3),
            shuf_FP_percentiles_5_95=[float(np.percentile(vals("FP"), 5)), float(np.percentile(vals("FP"), 95))])
        log("shuffle", res["shuffled moment, gb2 [R8, moment] offset 0, 100 copies"]); dump()

    elif part == "shifts":                                            # ------------- item 7 a-d
        F12 = H.read_feats(os.path.join(H.TAB, "f12.csv"), B0)
        for lab, S in (("ours v2", S2), ("ours v1", S1)):
            L = S["ours"]; use(B0, L); r = {}
            # a) offsets 0..7 for R8 and R8 without signs
            for key in ("R8", "R8_noop"):
                P = H.oof_many([np.c_[R12["%s_off%d" % (key, s)], mo] for s in range(8)], "gb", 20)
                per = [dict(ll=round(ll_of(p, L), 4), **alarms70(p, L, zone)) for p in P]
                r["%s by offset" % key] = per
                pe = np.mean(P, 0); r["%s offset ensemble" % key] = dict(ll=round(ll_of(pe, L), 4), **alarms70(pe, L, zone))
                r["%s offsets 1..7: LL range, FP range, AUC range" % key] = dict(ll=[min(x["ll"] for x in per[1:]), max(x["ll"] for x in per[1:])], FP=[min(x["FP"] for x in per[1:]), max(x["FP"] for x in per[1:])],
                                                                                auc=[min(x["auc"] for x in per[1:]), max(x["auc"] for x in per[1:])])
                r["%s offsets 0..7: LL range, FP range" % key] = dict(ll=[min(x["ll"] for x in per), max(x["ll"] for x in per)], FP=[min(x["FP"] for x in per), max(x["FP"] for x in per)])
            n_better_ll = sum(a["ll"] < b["ll"] for a, b in zip(r["R8_noop by offset"], r["R8 by offset"])); n_better_auc = sum(a["auc"] > b["auc"] for a, b in zip(r["R8_noop by offset"], r["R8 by offset"]))
            r["offsets where noop beats all-tokens: by LL / by AUC (of 8)"] = [int(n_better_ll), int(n_better_auc)]
            # b) token-class map (f12, shift 0, glue): [R8 without class] and [R8 only class]
            names = ["R8_without_" + k for k in ("mathop", "word", "digit", "bracket", "latex", "mixed", "punct", "space")] + ["R8_noblank_glue", "R8_blank_tok"] + \
                    ["R8_only_" + k for k in ("mathop", "word", "digit", "bracket", "latex", "mixed", "punct", "space")] + ["R8_all"]
            P = H.oof_many([np.c_[F12[k], mo] for k in names], "gb", 20)
            r["token class map ([variant, moment], offset 0)"] = {k: dict(ll=round(ll_of(p, L), 4), auc=alarms70(p, L, zone)["auc"], auc_zone=alarms70(p, L, zone)["auc_zone"], FP=alarms70(p, L, zone)["FP"],
                                                                         single_auc=round(auc(L["hard"][L["hard"] >= 0] == 1, F12[k][L["hard"] >= 0]), 3)) for k, p in zip(names, P)}
            # c) random removal of as many tokens as the task has math signs (10 seeds), offset 0 and phase-averaged
            keys = ["rand%d_noop" % s for s in range(10)] + ["rand%d_noop_ph" % s for s in range(10)] + ["R8_ph", "R8_noop_ph", "R8_rand_noop", "R8_rand_noop_ph"]
            P = H.oof_many([np.c_[R12[k], mo] for k in keys], "gb", 20)
            rd = {k: dict(ll=round(ll_of(p, L), 4), auc=alarms70(p, L, zone)["auc"], auc_zone=alarms70(p, L, zone)["auc_zone"], FP=alarms70(p, L, zone)["FP"]) for k, p in zip(keys, P)}
            r["random removal"] = rd
            for tag in ("rand%d_noop", "rand%d_noop_ph"):
                v = [rd[tag % s]["ll"] for s in range(10)]; a_ = [rd[tag % s]["auc"] for s in range(10)]
                r["random removal %s: LL min/median/max, AUC min/max" % tag] = [min(v), float(np.median(v)), max(v), min(a_), max(a_)]
            # d) transfer: scales 4, 16, layer 27 (offset 0)
            keys = ["R4", "R4_noop", "R8", "R8_noop", "R16", "R16_noop", "R8_L27", "R8_noop_L27"]
            P = H.oof_many([np.c_[R12[k], mo] for k in keys], "gb", 20)
            r["transfer of 'without signs' (offset 0)"] = {k: dict(ll=round(ll_of(p, L), 4), auc=alarms70(p, L, zone)["auc"], auc_zone=alarms70(p, L, zone)["auc_zone"], FP=alarms70(p, L, zone)["FP"]) for k, p in zip(keys, P)}
            res[lab] = r; dump(); log("shifts", lab)

    elif part == "orgt":                                              # ------------- item 7e + 8
        for lab, S in (("v2", S2), ("v1", S1)):
            pm = {}; r = {"dLL": {}}
            for lk, L in S.items():
                use(B0, L)
                P = H.oof_many([np.c_[R12["R8_off%d" % s], mo] for s in range(8)] + [np.c_[R12["R8_noop_off%d" % s], mo] for s in range(8)], "gb", 20)
                pa, pn = np.mean(P[:8], 0), np.mean(P[8:], 0); pm[lk] = (pa, pn)
                r["dLL"][lk] = dict(n_pos=int((L["hard"] == 1).sum()), all_tokens=dict(ll=round(ll_of(pa, L), 4), **alarms70(pa, L, zone)),
                                    no_signs=dict(ll=round(ll_of(pn, L), 4), **alarms70(pn, L, zone)),
                                    dll_nosigns_minus_all=boot_dll(pn, pa, L),
                                    offsets_noop_beats_all_by_LL=int(sum(ll_of(P[8 + s], L) < ll_of(P[s], L) for s in range(8))),
                                    offsets_noop_beats_all_by_AUC=int(sum(alarms70(P[8 + s], L)["auc"] > alarms70(P[s], L)["auc"] for s in range(8))))
                log(lab, lk, r["dLL"][lk])
            # item 8: cross table, main model (no signs); cell = AUC on the target (false alarms at 70% of the target's nonrobust)
            cross = {}
            for tk in S:
                cross["train " + tk] = {}
                for ek, E_ in S.items():
                    h = E_["hard"]; p = pm[tk][1]
                    a = alarms70(p, E_)
                    cross["train " + tk]["test " + ek] = dict(auc=a["auc"], FP=a["FP"], k=a["k"], n_pos=a["n_pos"], n_neg=a["n_neg"])
            r["cross_train_test_no_signs"] = cross
            cross2 = {}
            for tk in S:
                cross2["train " + tk] = {"test " + ek: dict(auc=alarms70(pm[tk][0], E_)["auc"], FP=alarms70(pm[tk][0], E_)["FP"]) for ek, E_ in S.items()}
            r["cross_train_test_all_tokens"] = cross2
            res[lab] = r; dump()

    res["seconds"] = round(time.time() - T0); dump()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
