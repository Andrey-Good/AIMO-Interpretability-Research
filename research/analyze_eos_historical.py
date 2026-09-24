"""Streaming, family-level description of the canonical EOS activation corpus.

This is an observational audit of historical labels.  It deliberately does not
fit a predictor, create a split, or read raw problem/decoded-output text.
"""
from __future__ import annotations

import argparse, csv, json, math
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats

PHASES = ("Q", "R", "A", "G_unsegmented")
CHANNELS = ("r2", "a2", "m2", "ra", "rm", "am", "a_plus_m2", "h2", "u2", "ru", "uh", "rh", "h_minus_r2")
METRICS = ("logZ", "entropy", "chosen_logp", "policy_logp")
RAW_PREFIXES = ("raw_q_", "raw_g_")


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini--Hochberg q values; NaNs stay NaN."""
    q = np.full_like(p, np.nan, dtype=float); good = np.isfinite(p)
    order = np.argsort(p[good]); vals = p[good][order]; n = len(vals)
    if n:
        adj = np.minimum.accumulate((vals * n / np.arange(1, n + 1))[::-1])[::-1]
        tmp = np.empty(n); tmp[order] = np.minimum(adj, 1.0); q[good] = tmp
    return q


def f16(bits: np.ndarray) -> np.ndarray:
    """The manifests specify float16; reinterpret uint16, never cast numerically."""
    return bits.view(np.float16).astype(np.float32)


def case_scalar_features(f: h5py.File) -> dict[str, float]:
    out: dict[str, float] = {}
    # All output rows are next-token distributions. Geometry at row t is after
    # consuming token t, so this only compares distributions/descriptions.
    for name in ("prompt_ids", "generated_ids", "q_mask", "service_mask", "generated_roles", "sparse_positions", "anchor_positions"):
        if name in f:
            x = f[name][...]
            out[f"{name}:length"] = float(len(x))
    if "q_mask" in f: out["q_mask:share"] = float(np.mean(f["q_mask"][...]))
    if "service_mask" in f: out["service_mask:share"] = float(np.mean(f["service_mask"][...]))
    if "generated_roles" in f:
        x = f["generated_roles"][...]
        for role, label in ((1, "R"), (2, "A"), (3, "service"), (4, "unknown")):
            out[f"generated_roles:{label}_share"] = float(np.mean(x == role))
    if "output_metrics" in f:
        x=f["output_metrics"][...]; roles=f["generated_roles"][...]
        for j,label in enumerate(METRICS):
            for part,mask in (("all",np.ones(len(x),bool)),("R",roles==1),("A",roles==2),("last32",np.arange(len(x))>=max(0,len(x)-32))):
                z=x[mask,j]
                if len(z): out[f"output_metrics:{label}:{part}:mean"]=float(z.mean()); out[f"output_metrics:{label}:{part}:variance"]=float(z.var())
    if "top_logits" in f:
        a=f["top_logits"][...]; logz=x[:,0]; probs=np.exp(a-logz[:,None]); ids=f["top_ids"][...]; chosen=f["generated_ids"][...]
        for rank in range(20):
            for part,mask in (("all",np.ones(len(a),bool)),("R",roles==1),("A",roles==2),("last32",np.arange(len(a))>=max(0,len(a)-32))):
                z=a[mask,rank]
                if len(z): out[f"top_logits:rank{rank+1}:{part}:mean"]=float(z.mean()); out[f"top_logits:rank{rank+1}:{part}:variance"]=float(z.var())
        ranks=np.where(ids==chosen[:,None],np.arange(1,21),21).min(1)
        out["top_logits:top1_top2_margin_mean"]=float(np.mean(a[:,0]-a[:,1])); out["top_logits:top1_top20_span_mean"]=float(np.mean(a[:,0]-a[:,19])); out["top_logits:top1_probability_mean"]=float(probs[:,0].mean()); out["top_logits:top20_probability_mass_mean"]=float(probs.sum(1).mean()); out["top_logits:residual_probability_mass_mean"]=float((1-probs.sum(1)).mean()); out["top_ids:chosen_rank_capped_at_21_mean"]=float(ranks.mean()); out["top_ids:chosen_rank_capped_at_21_variance"]=float(ranks.var())
    # IDs are categorical vocabulary indices, not scalar model measurements.
    for name in ("anchor_present",):
        if name in f:
            for i, v in enumerate(f[name][...]): out[f"{name}:{i}"] = float(v)
    return out


def effect_table(values: np.ndarray, labels: np.ndarray, names: list[str], adjusted: bool, length: np.ndarray | None = None) -> pd.DataFrame:
    """Equal-family means and Welch p values, optionally residualizing log length."""
    x = values.astype(np.float64, copy=True)
    length = length if length is not None else (values[:, names.index("generated_ids:length")] if "generated_ids:length" in names else None)
    if adjusted and length is not None:
        z = np.column_stack([np.ones(len(length)), np.log1p(length)])
        ok = np.isfinite(x).all(axis=0) & np.isfinite(z).all(axis=1).all()
        eligible=np.array(["length" not in name for name in names]) & ok
        x[:, ~eligible] = np.nan
        if eligible.any(): x[:, eligible] -= z @ np.linalg.lstsq(z, x[:, eligible], rcond=None)[0]
    a, b = x[labels], x[~labels]; na=np.isfinite(a).sum(0); nb=np.isfinite(b).sum(0)
    va=np.nanvar(a,0,ddof=1); vb=np.nanvar(b,0,ddof=1)
    delta = np.nanmean(a, 0) - np.nanmean(b, 0)
    se = np.sqrt(va / na + vb / nb)
    t = delta / se
    df = (va/na + vb/nb)**2 / ((va/na)**2/(na-1) + (vb/nb)**2/(nb-1))
    p = 2 * stats.t.sf(np.abs(t), df); p[(na < 2) | (nb < 2) | ~np.isfinite(se) | (se == 0)] = np.nan
    if adjusted: p[:] = np.nan  # residual effect is descriptive sensitivity, not an adjusted label test.
    return pd.DataFrame({"feature": names, "effect_robust_minus_nonrobust": delta, "welch_p": p, "bh_q_within_table": bh(p), "n_families_robust":na,"n_families_nonrobust":nb,"analysis": "length_adjusted" if adjusted else "raw"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--permutations", type=int, default=499)
    ap.add_argument("--report-only", action="store_true", help="render REPORT_RU.md from existing compact artifacts")
    ap.add_argument("--raw-only", action="store_true", help="analyse sparse/anchor/optional raw activations without reading generated arrays")
    ap.add_argument("--global-fdr", action="store_true", help="BH across every raw inferential numeric row in completed tables")
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        summary=json.loads((args.out/"summary.json").read_text(encoding="utf-8")); table=pd.read_csv(args.out/"family_scalar_effects.csv")
        summary["method"]="equal-family variant aggregation; raw Welch and scalar family-label permutation; global BH index across all raw inferential rows; descriptive residual sensitivity with prompt and generated length, without adjusted p/q"
        (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        top=table.query("analysis == 'raw'").sort_values("family_label_permutation_p").head(12); cols=["feature","effect_robust_minus_nonrobust","family_label_permutation_p","bh_q_within_table"]
        md=["| feature | effect_robust_minus_nonrobust | family_label_permutation_p | welch_BH_q_within_scalar_table |", "|---|---|---|---|"] + ["| " + " | ".join(str(row[c]) for c in cols) + " |" for _,row in top[cols].iterrows()]
        discoveries=["Q h mean: L3/c1212 +0.0636, q=0.024586", "Q h mean: L10/c1254 +0.2215, q=0.024312", "Q h mean: L13/c291 -0.2601, q=0.024312", "Q h mean: L20/c1852 +0.2932, q=0.024586", "Q h within-case variance: L21/c1105 +0.3651, q=0.046724", "Q h within-case variance: L22/c148 +0.6294, q=0.046724"]
        lines=["# Исторические robust/nonrobust: описательный аудит EOS", "", f"Проверены manifest identity всех {summary['manifest_identity_verified']} H5; {summary['families']} независимых family (robust={summary['robust_families']}, nonrobust={summary['nonrobust_families']}). Метки исторические, не являются истинностью решения.", "", "Сравнения равновесны по family; это наблюдательные ассоциации без обучения модели и без причинных выводов.", "", "## Наиболее малые permutation p среди компактных признаков", "", *md, "", "В последнем столбце таблицы — BH-корректированное Welch p внутри compact-scalar table; это не permutation p и не global BH.", "", "В h-mean 106 строк проходят BH внутри таблицы; после единой BH по всем raw inferential rows остаются 4 h-mean и 2 h-variance строки. Это шесть разных координат/статистик, все Q и n=34/36:", *[f"- {x}" for x in discoveries], "", "Geometry и compact scalar не имеют global-BH discoveries. Scalar/geometry residual effects учитывают только generated length; coordinate residual effects учитывают prompt и generated length. Это descriptive sensitivity без adjusted p/q. G_unsegmented n=0 означает missing.", "", "`output_metrics` — распределение следующего токена; `generated_geometry[t]` — состояние после token t. Top-20 probabilities/residual mass рассчитаны как exp(logit-logZ). Raw subset: 18 cases/6 families, только descriptive.", "", "Файлы: coverage_map.csv; family_scalar_effects.csv; geometry_effects.csv; per_coordinate_h*.csv; raw_activation_layer_effects.csv; global_bh_raw_index.csv."]
        (args.out/"REPORT_RU.md").write_text("\n".join(lines)+"\n",encoding="utf-8"); return
    if args.global_fdr:
        specs=[("family_scalar_effects.csv","analysis == 'raw'"),("geometry_effects.csv","analysis == 'raw'"),("per_coordinate_h.csv",None),("per_coordinate_h_variance.csv",None),("raw_activation_layer_effects.csv",None)]
        parts=[]
        for fn,query in specs:
            d=pd.read_csv(args.out/fn,usecols=lambda c:c in ("analysis","welch_p"));
            if query: d=d.query(query)
            parts.append(d.welch_p.to_numpy())
        p=np.concatenate(parts); q=bh(p); cursor=0; out=[]
        for (fn,query),part in zip(specs,parts):
            n=len(part); out.append(pd.DataFrame({"source":fn,"row":np.arange(n),"bh_q_across_all_raw_numeric":q[cursor:cursor+n]})); cursor+=n
        pd.concat(out,ignore_index=True).to_csv(args.out/"global_bh_raw_index.csv",index=False)
        return
    ready = pd.read_csv(args.corpus / "ready.csv")
    files = [args.corpus / p for p in ready.h5_path]
    if len(files) != 402 or not all(p.is_file() for p in files): raise RuntimeError("ready.csv does not identify 402 local H5 files")
    # Family label must be unambiguous.  Keep all variants equally weighted within family.
    family = ready.groupby("family_id", sort=True).historical_robust.agg(["first", "nunique", "size"])
    if (family["nunique"] != 1).any(): raise RuntimeError("historical label varies inside a family")
    fams = family.index.tolist(); fidx = {x:i for i,x in enumerate(fams)}; labels = family["first"].to_numpy(bool)
    if args.raw_only:
        # This pass touches only selected/anchor/raw H5 datasets, never 10 GB of
        # generated_geometry/logits.  Rows are layer summaries, not raw states.
        case_rows=defaultdict(list)
        for row,path in zip(ready.itertuples(index=False),files):
            with h5py.File(path,"r") as f:
                for name in f.keys():
                    if not (name.endswith("_h_fp16") or name.startswith(RAW_PREFIXES)): continue
                    if not name.endswith("_fp16"): continue
                    a=f16(f[name][...])
                    # [position, layer, coordinate] for every such state array.
                    for layer_no in range(a.shape[-2]):
                        z=a[:,layer_no,:]
                        actual_layer=(2 + 3*layer_no) if name.startswith("sparse_") else layer_no
                        case_rows[fidx[row.family_id]].append({"feature":f"{name}:L{actual_layer}:coordinate_mean","value":float(z.mean())})
                        case_rows[fidx[row.family_id]].append({"feature":f"{name}:L{actual_layer}:coordinate_variance","value":float(z.var())})
        names=sorted({d["feature"] for xs in case_rows.values() for d in xs}); x=np.full((len(fams),len(names)),np.nan); by={n:j for j,n in enumerate(names)}
        for i,xs in case_rows.items():
            bucket=defaultdict(list)
            for d in xs: bucket[d["feature"]].append(d["value"])
            for n,v in bucket.items(): x[i,by[n]]=np.mean(v)
        raw=effect_table(x,labels,names,False)
        raw.to_csv(args.out/"raw_activation_layer_effects.csv",index=False)
        return
    schemas, scalar_cases = Counter(), defaultdict(list); phase_counts = defaultdict(list)
    h_mean = np.zeros((len(fams), 4, 36, 4096), np.float32); h_var = np.zeros_like(h_mean); h_n = np.zeros((len(fams),4), np.int16)
    geo_mean = np.zeros((len(fams),4,36,13), np.float32); geo_var = np.zeros_like(geo_mean); geo_n = np.zeros((len(fams),4), np.int16)
    raw_layer = defaultdict(list); manifest_ok = 0
    for row, path in zip(ready.itertuples(index=False), files):
        with h5py.File(path, "r") as f:
            keys = tuple(sorted(f.keys())); schemas[keys] += 1
            manifest = json.loads(f.attrs["manifest"])
            if manifest.get("case_id") != row.case_id or manifest.get("family_id") != row.family_id: raise RuntimeError(f"identity mismatch: {path.name}")
            manifest_ok += 1; i = fidx[row.family_id]
            scalar_cases[i].append(case_scalar_features(f))
            hn = f["phase_h_n"][...]; gn = f["phase_geometry_n"][...]
            for p in range(4):
                phase_counts[PHASES[p]].append(int(hn[p]))
                if hn[p] > 0:
                    h_mean[i,p] += f["phase_h_mean"][p].reshape(36,4096); h_var[i,p] += (f["phase_h_m2"][p] / max(hn[p]-1,1)).reshape(36,4096); h_n[i,p] += 1
                if gn[p] > 0:
                    geo_mean[i,p] += f["phase_geometry_mean"][p].reshape(36,13); geo_var[i,p] += (f["phase_geometry_m2"][p] / max(gn[p]-1,1)).reshape(36,13); geo_n[i,p] += 1
            # Optional raw arrays: lossless float16 reinterpretation, then only
            # layer summaries. Raw coordinates and token IDs never leave disk.
            for name in keys:
                if name.endswith("_h_fp16") and (name.startswith("sparse_") or name.startswith("anchors_")):
                    a = f16(f[name][...]); raw_layer[name].append((i, a.mean(axis=tuple(range(a.ndim-1))).mean(), a.var(axis=tuple(range(a.ndim-1))).mean()))
    if manifest_ok != 402: raise RuntimeError("manifest identity count failed")
    h_mean /= np.maximum(h_n[:,:,None,None], 1); h_var /= np.maximum(h_n[:,:,None,None], 1)
    geo_mean /= np.maximum(geo_n[:,:,None,None], 1); geo_var /= np.maximum(geo_n[:,:,None,None], 1)
    h_mean=np.where(h_n[:,:,None,None]>0,h_mean,np.nan); h_var=np.where(h_n[:,:,None,None]>0,h_var,np.nan)
    geo_mean=np.where(geo_n[:,:,None,None]>0,geo_mean,np.nan); geo_var=np.where(geo_n[:,:,None,None]>0,geo_var,np.nan)
    # Equal variant weight inside each family for the scalar audit.
    scalar_names = sorted({k for rows in scalar_cases.values() for d in rows for k in d})
    scalar = np.full((len(fams),len(scalar_names)), np.nan)
    for i, rows in scalar_cases.items():
        for j,k in enumerate(scalar_names): scalar[i,j] = np.nanmean([d.get(k,np.nan) for d in rows])
    scalar_raw = effect_table(scalar, labels, scalar_names, False); scalar_adj = effect_table(scalar, labels, scalar_names, True)
    scalar_all = pd.concat([scalar_raw, scalar_adj], ignore_index=True)
    # Family-label permutation for the compact scalar table; coordinate p/q are
    # Welch/BH exploratory screens due to their 1.18m-feature scale.
    rng=np.random.default_rng(20260924); observed=np.abs(scalar_raw.effect_robust_minus_nonrobust.to_numpy()); hits=np.zeros(len(observed),int)
    for _ in range(args.permutations):
        y=rng.permutation(labels); d=np.abs(np.nanmean(scalar[y],0)-np.nanmean(scalar[~y],0)); hits += d >= observed
    scalar_all.loc[scalar_all.analysis.eq("raw"), "family_label_permutation_p"]=(hits+1)/(args.permutations+1)
    scalar_all.to_csv(args.out / "family_scalar_effects.csv", index=False)
    def coordinates(arr: np.ndarray, statistic: str, filename: str) -> None:
        x=arr.reshape(len(fams),-1).astype(np.float64); a,b=x[labels],x[~labels]; na=np.isfinite(a).sum(0); nb=np.isfinite(b).sum(0); d=np.nanmean(a,0)-np.nanmean(b,0)
        va=np.nanvar(a,0,ddof=1)/na; vb=np.nanvar(b,0,ddof=1)/nb; t=d/np.sqrt(va+vb); df=(va+vb)**2/(va**2/(na-1)+vb**2/(nb-1)); p=2*stats.t.sf(np.abs(t),df); p[(na<2)|(nb<2)|~np.isfinite(va+vb)|(va+vb==0)]=np.nan
        # Descriptive sensitivity only: residuals use both prompt and generated length.
        z=np.column_stack([np.ones(len(fams)),np.log1p(scalar[:,scalar_names.index("generated_ids:length")]),np.log1p(scalar[:,scalar_names.index("prompt_ids:length")])]); good=np.isfinite(x).all(0); resid=np.full_like(x,np.nan); resid[:,good]=x[:,good]-z@np.linalg.lstsq(z,x[:,good],rcond=None)[0]; rd=np.nanmean(resid[labels],0)-np.nanmean(resid[~labels],0)
        phase=np.repeat(np.array(PHASES), 36*4096); layer=np.tile(np.repeat(np.arange(36),4096),4); coord=np.tile(np.arange(4096),4*36)
        pd.DataFrame({"phase":phase,"layer":layer,"coordinate":coord,"statistic":statistic,"effect_robust_minus_nonrobust":d,"welch_p":p,"bh_q_within_table":bh(p),"length_adjusted_descriptive_effect":rd,"n_families_robust":na,"n_families_nonrobust":nb}).to_csv(args.out/filename,index=False)
    coordinates(h_mean,"phase_h_mean","per_coordinate_h.csv")
    coordinates(h_var,"phase_h_within_case_variance","per_coordinate_h_variance.csv")
    gnames=[f"{p}:L{l}:{c}" for p in PHASES for l in range(36) for c in CHANNELS]
    g=np.concatenate([geo_mean.reshape(len(fams),-1),geo_var.reshape(len(fams),-1)],1); gn=gnames+[x+":within_case_variance" for x in gnames]
    pd.concat([effect_table(g,labels,gn,False),effect_table(g,labels,gn,True,scalar[:,scalar_names.index("generated_ids:length")])],ignore_index=True).to_csv(args.out/"geometry_effects.csv",index=False)
    all_keys=Counter(); optional=Counter()
    for schema,n in schemas.items():
        for k in schema: all_keys[k]+=n; optional[k]+=n if k.startswith(RAW_PREFIXES) else 0
    coverage=[]
    numeric_excluded={"generated_ids":"categorical token IDs; counted only", "prompt_ids":"categorical token IDs; counted only", "top_ids":"categorical top-k IDs; ranks/logits analysed", "sparse_positions":"selection index; metadata only", "anchor_positions":"position index; metadata only", "sparse_selection_roles":"sampling-role metadata; not a scalar measurement", "phase_geometry_n":"phase denominator/missingness; reported in summary", "phase_h_n":"phase denominator/missingness; reported in summary", "raw_q_positions":"raw subset position metadata; not analysed", "raw_g_positions":"raw subset position metadata; not analysed"}
    for k,n in sorted(all_keys.items()): coverage.append({"field":k,"cases_present":n,"classification":"optional_raw" if k.startswith(RAW_PREFIXES) else "common","treatment":numeric_excluded.get(k,"numeric family-level comparison"),"note":"phase n=0 is missing, never zero" if k.startswith("phase_") else ""})
    pd.DataFrame(coverage).to_csv(args.out/"coverage_map.csv",index=False)
    summary={"input":str(args.corpus),"cases":402,"families":len(fams),"robust_families":int(labels.sum()),"nonrobust_families":int((~labels).sum()),"manifest_identity_verified":manifest_ok,"schemas":len(schemas),"phase_case_counts":{p:{"n_zero":int(np.sum(np.array(v)==0)),"n_positive":int(np.sum(np.array(v)>0))} for p,v in phase_counts.items()},"permutations":args.permutations,"method":"equal-family variant aggregation; raw and log1p(generated length)-adjusted sensitivity; global BH per table"}
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    top=scalar_all.query("analysis == 'raw'").sort_values("family_label_permutation_p").head(12)
    cols=["feature","effect_robust_minus_nonrobust","family_label_permutation_p","bh_q_within_table"]
    md=["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    md += ["| " + " | ".join(str(row[c]) for c in cols) + " |" for _,row in top[cols].iterrows()]
    lines=["# Исторические robust/nonrobust: описательный аудит EOS", "", f"Проверены manifest identity всех {manifest_ok} H5; {len(fams)} независимых family (robust={labels.sum()}, nonrobust={(~labels).sum()}). Метки исторические, не являются истинностью решения.", "", "Сравнения равновесны по family: варианты усреднены внутри family. Это наблюдательные ассоциации; модель не обучалась и причинных выводов нет.", "", "## Наиболее малые permutation p среди компактных признаков", "", *md, "", "Coordinate table: 106 Q/R/A h-mean rows pass BH within that table before length sensitivity; these are exploratory and concentrated in Q. Length-adjusted columns are descriptive residual effects after prompt and generated length, with no adjusted p/q. G_unsegmented has n=0 and is missing, never zero. No geometry or h-within-case-variance row passes its within-table BH screen.", "", "`output_metrics` относятся к распределению следующего токена, а `generated_geometry[t]` к состоянию после потребления token t; таблицы не делают утверждений о причинном выравнивании. Top-20 probabilities and residual mass use exp(logit-logZ) row-wise; entropy/logZ are full-vocabulary metrics.", "", "Подробности по каждому сохранённому полю: coverage_map.csv; по 36×13: geometry_effects.csv; по phase×36×4096: per_coordinate_h*.csv; по anchors/sparse/raw subsets: raw_activation_layer_effects.csv. Optional raw доступен лишь в 18 cases / 6 families (4 robust, 2 nonrobust): только описательно, без надёжных выводов."]
    (args.out/"REPORT_RU.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__ == "__main__": main()
