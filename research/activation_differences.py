"""Label-blind stored-EOS features. CLI checkpoint never fits or evaluates a predictor.

All arithmetic is float64; source generated geometry is read in <=256-step chunks.
Full selected-token and early original-step windows deliberately have different masks.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "8")

import h5py
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/activation-differences-study"
CACHE = ROOT / ".runtime/activation-differences-study-v1"
CHANNELS = ("r2", "a2", "m2", "ra", "rm", "am", "a_plus_m2", "h2", "u2", "ru", "uh", "rh", "h_minus_r2")
DERIVED = ("cos_ra", "cos_rm", "cos_am", "cos_ru", "cos_uh", "cos_rh", "a2_over_r2", "m2_over_r2", "h_minus_r2_over_r2", "a_plus_m2_over_a2_plus_m2", "det_Gram_ram_normalized", "det_Gram_ruh_normalized")
SPARSE_LAYERS = np.array([2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35])
DEPTHS = ("all", "early", "middle", "late") + tuple(f"b{i:02d}" for i in range(36))
STATS = ("mean", "sample_sd", "q10", "q50", "q90")
PROJECTIONS = np.random.default_rng(93003).choice([-1., 1.], (4096, 8)) / 64
FEATURE_VERSION = "activation-differences-features-v2-cosine-energy-relative-catalogue"


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, x):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def finite(x, name):
    if not np.isfinite(x).all():
        raise ValueError(f"nonfinite source: {name}")
    return x


def fp16(bits):
    if bits.dtype != np.dtype("uint16"):
        raise ValueError("expected uint16 native FP16 bits")
    return finite(np.asarray(bits, dtype="<u2").view("<f2").astype(np.float64), "FP16")


def divide(a, b):
    out = np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan)
    return np.divide(a, b, out=out, where=np.asarray(b) > 1e-12)


def cosine(a, b):
    ea=np.sum(a*a,axis=-1); eb=np.sum(b*b,axis=-1)
    valid=(ea>1e-12)&(eb>1e-12)
    result=np.full(np.broadcast_shapes(np.shape(ea),np.shape(eb)),np.nan)
    np.divide(np.sum(a*b,axis=-1),np.sqrt(ea*eb),out=result,where=valid)
    return np.clip(result,-1,1)


def energies(x):
    if np.any(x < -(1e-6 + 1e-5 * np.abs(x))):
        raise ValueError("negative energy exceeds registered tolerance")
    return np.maximum(x, 0)


def geometry_derived(g):
    e = g.copy()
    e[..., [0, 1, 2, 6, 7, 8, 12]] = energies(e[..., [0, 1, 2, 6, 7, 8, 12]])
    c=[]
    for i,j,d in ((0,1,3),(0,2,4),(1,2,5),(0,8,9),(8,7,10),(0,7,11)):
        value=np.full(e.shape[:-1],np.nan)
        np.divide(e[...,d],np.sqrt(e[...,i]*e[...,j]),out=value,where=(e[...,i]>1e-12)&(e[...,j]>1e-12))
        c.append(np.clip(value,-1,1))
    ratios = [divide(e[...,1],e[...,0]), divide(e[...,2],e[...,0]),
              divide(e[...,12],e[...,0]), divide(e[...,6],e[...,1]+e[...,2])]
    determinants = [1 + 2*a*b*c0 - a*a - b*b - c0*c0 for a,b,c0 in ((c[0],c[1],c[2]), (c[3],c[4],c[5]))]
    return e, np.stack(c + ratios + determinants, axis=-1)


def depth_values(x):
    return np.concatenate([x.mean(axis=1, keepdims=True),
                           *(x[:,a:a+12].mean(axis=1,keepdims=True) for a in (0,12,24)), x], axis=1)


def windows(mask):
    ids = np.flatnonzero(mask)
    n = len(ids)
    result = {"full": ids, "prefix256": ids[:256], "tail256": ids[-256:]}
    for j in range(8):
        result[f"relative_bin{j}"] = ids[(np.arange(n)*8//max(n,1)) == j]
    return result


class Features:
    def __init__(self):
        self.values, self.counts, self.groups = {}, {}, {}

    def add(self, name, value, count=1, group=None):
        if name in self.values:
            raise ValueError(f"duplicate feature {name}")
        self.values[name] = float(value)
        self.counts[name] = int(count) if np.isfinite(value) else 0
        if group:
            self.groups[name] = group

    def stats(self, prefix, x, names, indices, group=None, means_only=False, group_mean_only=False):
        x = np.asarray(x).reshape(len(x), len(names))
        selected = x[indices]
        for k, name in enumerate(names):
            v = selected[:,k]
            v = v[np.isfinite(v)]
            vals = [v.mean() if len(v) else np.nan,
                    v.std(ddof=1) if len(v)>1 else np.nan]
            if not means_only:
                vals += list(np.quantile(v,[.1,.5,.9])) if len(v) else [np.nan]*3
            for stat, val in zip(STATS[:1] if means_only else STATS, vals):
                self.add(f"{prefix}/{name}/{stat}", val, len(v), group if not group_mean_only or stat=="mean" else None)


def verified_read(h5, name, logical):
    ds = h5[name]
    expected = json.loads(h5.attrs["payload"])[name]
    if list(ds.shape) != expected["shape"] or str(ds.dtype) != expected["dtype"]:
        raise ValueError(f"payload schema: {name}")
    h = hashlib.sha256()
    out = np.empty(ds.shape, ds.dtype)
    # Raw vectors can be wide: use eight snapshots per chunk.
    chunk = 8 if name.startswith("raw_") and "fp16" in name else 256
    for start in range(0,len(ds),chunk):
        block = ds[start:start+chunk]
        finite(block, name)
        h.update(block.tobytes(order="C"))
        out[start:start+chunk] = block
        logical[0] += block.size
    if h.hexdigest() != expected["sha256"]:
        raise ValueError(f"payload checksum: {name}")
    return out


def verify_geometry_stream(h5, name, logical, path):
    ds = h5[name]
    expected = json.loads(h5.attrs["payload"])[name]
    if list(ds.shape) != expected["shape"] or str(ds.dtype) != expected["dtype"]:
        raise ValueError(f"payload schema: {name}")
    out = np.memmap(path, mode="w+", dtype=np.float64, shape=ds.shape)
    h = hashlib.sha256()
    for start in range(0,len(ds),256):
        block = finite(ds[start:start+256],name)
        h.update(block.tobytes())
        out[start:start+256] = block
        logical[0] += block.size
    if h.hexdigest() != expected["sha256"]:
        raise ValueError(f"payload checksum: {name}")
    return out


def output_features(book, metrics, logits, top_ids, chosen, mask):
    if np.any(metrics[:,3] != 0):
        raise ValueError("policy logp not zero under greedy")
    centered = logits - metrics[:,0,None]
    prob = np.exp(centered)
    mass = prob.sum(axis=1)
    if np.any((prob < -1e-5)|(prob > 1+1e-5)) or np.any((mass < -1e-5)|(mass > 1+1e-5)):
        raise ValueError("top20 probability mass outside tolerance")
    prob = np.clip(prob,0,1)
    mass = np.clip(mass,0,1)
    data = np.column_stack([metrics[:,:2],-metrics[:,2], metrics[:,3], logits[:,0]-logits[:,1],
                            logits[:,0]-logits[:,-1], mass, 1-mass,
                            -(prob*centered).sum(axis=1), centered, prob])
    names = ["logZ","entropy","surprisal","policy_logp","gap1_2","gap1_20","top20_mass","tail_mass","top20_partial_entropy"]
    names += [f"rank{i+1}_centered_logit" for i in range(20)] + [f"rank{i+1}_probability" for i in range(20)]
    for window, ids in windows(mask).items():
        for k,name in enumerate(names):
            group = "O" if name != "policy_logp" else None
            book.stats(f"output/{window}",data[:,k:k+1],[name],ids,group,group_mean_only=window.startswith("relative"))
    early = np.arange(min(256,len(chosen)))
    for k,name in enumerate(names[:9]):
        if name != "policy_logp":
            for stat,val in zip(STATS[:2], [data[early,k].mean(),data[early,k].std(ddof=1) if len(early)>1 else np.nan]):
                book.add(f"early/output/{name}/{stat}",val,len(early),"early_O")
    for window,ids in list(windows(mask).items()) + [("early",early)]:
        t,c = top_ids[ids], chosen[ids]
        present = t == c[:,None]
        ranks = np.argmax(present,axis=1)+1
        rank_present = present.any(axis=1)
        jac = [len(set(a)&set(b))/len(set(a)|set(b)) for a,b in zip(t[:-1],t[1:])]
        vals = [rank_present.mean() if len(c) else np.nan,
                ranks[rank_present].mean() if rank_present.any() else np.nan,
                np.mean(t[1:,0]!=t[:-1,0]) if len(t)>1 else np.nan,
                np.mean(jac) if jac else np.nan,
                np.mean(c[1:]==c[:-1]) if len(c)>1 else np.nan,
                len(np.unique(c))/len(c) if len(c) else np.nan]
        for name,val in zip(("chosen_in_top20_rate","chosen_rank_mean_when_present","adjacent_top1_change_rate","adjacent_top20_jaccard_mean","adjacent_generated_repeat_rate","unique_generated_fraction"), vals):
            book.add(f"ids/{window}/{name}",val,len(c),"early_O" if window=="early" else "O")
    ids = np.flatnonzero(mask)
    entropy = metrics[ids,1]
    slope = np.polyfit(np.linspace(0,1,len(ids)),entropy,1)[0] if len(ids)>1 else np.nan
    for sid,name in (("s01_entropy","entropy"),("s02_surprisal","surprisal"),("s03_margin","gap1_2"),("s04_tail_mass","tail_mass")):
        book.add(sid,book.values[f"output/full/{name}/mean"],len(ids),"scalar")
    book.add("s05_entropy_sd",book.values["output/full/entropy/sample_sd"],len(ids),"scalar")
    book.add("s06_entropy_slope",slope,len(ids),"scalar")
    book.add("s07_entropy_late_early",book.values["output/tail256/entropy/mean"]-book.values["output/prefix256/entropy/mean"],len(ids),"scalar")


def geometry_features(book, g, mask, prompt, qmask):
    names = [f"{depth}/{channel}" for depth in DEPTHS for channel in CHANNELS]
    # Only one expanded channel family is retained at a time, keeping peak RAM bounded.
    for ci,channel in enumerate(CHANNELS):
        x = depth_values(g[:,:,ci:ci+1]).reshape(len(g),40)
        for window,ids in windows(mask).items():
            book.stats(f"geometry/{window}/{channel}",x,DEPTHS,ids)
            if window in ("full","prefix256","tail256"):
                for bi,band in enumerate(DEPTHS[1:4],1):
                    v = x[ids,bi]
                    for stat,val in zip(STATS[:2],[v.mean() if len(v) else np.nan,v.std(ddof=1) if len(v)>1 else np.nan]):
                        book.add(f"G/{window}/{channel}/{band}/{stat}",val,len(v),"G")
        early = np.arange(min(256,len(g)))
        for bi,band in enumerate(DEPTHS[1:4],1):
            for stat,val in zip(STATS[:2],[x[early,bi].mean(),x[early,bi].std(ddof=1) if len(early)>1 else np.nan]):
                book.add(f"early/geometry/{channel}/{band}/{stat}",val,len(early),"early_G")
        transformed = np.log1p(energies(g[:,:,ci])) if ci in (0,1,2,6,7,8,12) else np.arcsinh(g[:,:,ci])
        means = transformed[mask].mean(axis=0) if mask.any() else np.full(36,np.nan)
        for bi,val in enumerate(means):
            book.add(f"geometry_transformed/{channel}/b{bi:02d}",val,int(mask.sum()))
        book.add(f"geometry_transformed/{channel}/all",means.mean(),int(mask.sum()))
    derived = np.empty((*g.shape[:2],12),dtype=np.float64)
    for start in range(0,len(g),256):
        _,derived[start:start+256] = geometry_derived(np.asarray(g[start:start+256]))
    for di,name in enumerate(DERIVED):
        x = depth_values(derived[:,:,di:di+1]).reshape(len(g),40)
        for window in ("full","prefix256","tail256"):
            ids = windows(mask)[window]
            for stat in STATS[:2]:
                for bi,depth in enumerate(DEPTHS):
                    v=x[ids,bi]; v=v[np.isfinite(v)]
                    val=v.mean() if stat=="mean" and len(v) else v.std(ddof=1) if stat=="sample_sd" and len(v)>1 else np.nan
                    book.add(f"derived/{window}/{name}/{depth}/{stat}",val,len(v),"G" if stat=="mean" and depth in DEPTHS[1:4] else None)
        early=np.arange(min(256,len(g)))
        for bi,band in enumerate(DEPTHS[1:4],1):
            v=x[early,bi]; v=v[np.isfinite(v)]
            for stat,val in zip(STATS[:2],[v.mean() if len(v) else np.nan,v.std(ddof=1) if len(v)>1 else np.nan]):
                book.add(f"early/derived/{name}/{band}/{stat}",val,len(v),"early_G")
    for sid,channel in (("s08_loga2","a2"),("s09_logm2","m2"),("s10_logr2","r2"),("s11_logh2","h2")):
        book.add(sid,book.values[f"geometry_transformed/{channel}/all"],int(mask.sum()),"scalar")
    for sid,di in (("s12_cosam",2),("s13_cosra",0),("s14_cosrm",1),("s15_update_ratio",8),("s16_branch_cancel",9),("s17_cosrh",5)):
        vals=derived[mask,:,di]; vals=vals[np.isfinite(vals)]
        book.add(sid,vals.mean() if len(vals) else np.nan,len(vals),"scalar")
    for ci,channel in enumerate(CHANNELS):
        x=depth_values(prompt[:,:,ci:ci+1]).reshape(len(prompt),40)
        book.stats(f"prompt_Q/{channel}",x,DEPTHS,np.flatnonzero(qmask))
    # Explicit next-token pairing: post-token geometry[t] with pre-token output[t+1]
    return derived


def phase_features(book, arrays):
    n=arrays["phase_h_n"]
    if not np.array_equal(n,arrays["phase_geometry_n"]) or np.any(n<0):
        raise ValueError("phase counts disagree")
    gm=arrays["phase_geometry_mean"].reshape(4,36,13).astype(np.float64)
    gv=energies(arrays["phase_geometry_m2"].reshape(4,36,13).astype(np.float64))
    hm=arrays["phase_h_mean"].reshape(4,36,4096).astype(np.float64)
    hv=energies(arrays["phase_h_m2"].reshape(4,36,4096).astype(np.float64))
    discrepancies=[]
    for pi,phase in enumerate(("Q","R","A","G_unsegmented")):
        book.add(f"metadata/phase_{phase}_n",n[pi])
        book.add(f"L/log_{phase}_n",np.log1p(n[pi]),group="L") if pi<3 else None
        book.add(f"L/{phase}_missing",n[pi]==0,group="L") if pi<3 else None
        for kind,values in (("mean",gm[pi] if n[pi]>0 else np.full((36,13),np.nan)),
                            ("variance",gv[pi]/(n[pi]-1) if n[pi]>1 else np.full((36,13),np.nan))):
            for bi in range(36):
                for ci,channel in enumerate(CHANNELS):
                    book.add(f"phase_geometry/{phase}/{kind}/b{bi:02d}/{channel}",values[bi,ci],int(n[pi]))
            if pi<3:
                for a,band in zip((0,12,24),DEPTHS[1:4]):
                    for ci,channel in enumerate(CHANNELS):
                        book.add(f"G/phase_geometry/{phase}/{kind}/{band}/{channel}",values[a:a+12,ci].mean(),int(n[pi]),"G")
        if pi>=3:
            continue
        mean=hm[pi] if n[pi]>0 else np.full((36,4096),np.nan)
        variance=hv[pi]/(n[pi]-1) if n[pi]>1 else np.full((36,4096),np.nan)
        mean_energy=(mean*mean).sum(axis=1)
        trace=variance.sum(axis=1)
        cancellation=divide(mean_energy,mean_energy+(n[pi]-1)/max(n[pi],1)*trace) if n[pi]>1 else np.full(36,np.nan)
        norm=np.sqrt(mean_energy)
        unit=divide(mean,norm[:,None])
        projections=unit @ PROJECTIONS
        coordinate=np.quantile(mean,[.1,.5,.9],axis=1).T
        vcoordinate=np.quantile(variance,[.1,.5,.9],axis=1).T
        vshare=divide(np.partition(variance,-32,axis=1)[:,-32:].sum(axis=1),trace)
        for bi in range(36):
            for name,val in (("log_mean_norm2",np.log1p(mean_energy[bi])),("log_trace_variance",np.log1p(trace[bi])),("cancellation",cancellation[bi])):
                book.add(f"phase_h/{phase}/b{bi:02d}/{name}",val,int(n[pi]),"V")
            for qi,q in enumerate((10,50,90)):
                book.add(f"phase_h/{phase}/b{bi:02d}/mean_q{q}",coordinate[bi,qi],int(n[pi]))
                book.add(f"phase_h/{phase}/b{bi:02d}/variance_q{q}",vcoordinate[bi,qi],int(n[pi]))
            book.add(f"phase_h/{phase}/b{bi:02d}/top32_variance_share",vshare[bi],int(n[pi]))
            for ri,val in enumerate(projections[bi]):
                book.add(f"phase_h/{phase}/b{bi:02d}/projection{ri}",val,int(n[pi]),"V")
        if n[pi]>0:
            rhs=(hm[pi]*hm[pi]).sum(axis=1)+hv[pi].sum(axis=1)/n[pi]
            discrepancy=np.abs(rhs-gm[pi,:,7])/np.maximum(np.abs(gm[pi,:,7]),1e-12)
            discrepancies.extend(discrepancy.tolist())
            if discrepancy.max()>0.01:
                raise ValueError(f"phase h energy identity {phase}: {discrepancy.max()}")
    for left,right in ((0,1),(1,2)):
        phases=("Q","R","A")
        vals=cosine(hm[left],hm[right]) if n[left]>0 and n[right]>0 else np.full(36,np.nan)
        for bi,val in enumerate(vals):
            book.add(f"phase_h/{phases[left]}{phases[right]}/b{bi:02d}/cosine",val,min(n[left],n[right]),"V")
        book.add("s21_QR_cos" if left==0 else "s22_RA_cos",np.mean(vals),min(n[left],n[right]),"scalar")
        for bi in range(36):
            for ci,channel in enumerate(CHANNELS):
                val=gm[left,bi,ci]-gm[right,bi,ci] if n[left]>0 and n[right]>0 else np.nan
                book.add(f"phase_geometry/{phases[left]}_minus_{phases[right]}/b{bi:02d}/{channel}",val,min(n[left],n[right]))
    for sid,name in (("s18_R_mean_norm","log_mean_norm2"),("s19_R_trace_var","log_trace_variance"),("s20_R_cancellation","cancellation")):
        book.add(sid,np.mean([book.values[f"phase_h/R/b{bi:02d}/{name}"] for bi in range(36)]),int(n[1]),"scalar")
    return max(discrepancies,default=0.)


def vector_summary(book,prefix,x,layers,group=None):
    """x = snapshots x blocks x coordinates; projections average unit directions.

    Coordinate quantiles pool snapshots and coordinates within each block.
    Sparse subsets are separate descriptions; each stored position occurs once per subset.
    """
    norms=np.sqrt((x*x).sum(axis=2))
    unit=divide(x,norms[:,:,None])
    for bi,layer in enumerate(layers):
        values=norms[:,bi]
        stats=[values.mean() if len(x) else np.nan,values.std(ddof=1) if len(x)>1 else np.nan]
        stats+=list(np.quantile(values,[.1,.5,.9])) if len(x) else [np.nan]*3
        for stat,val in zip(STATS,stats):
                book.add(f"{prefix}/b{layer:02d}/norm/{stat}",val,len(x),group if stat in STATS[:2] else None)
        q=np.quantile(x[:,bi,:],[.1,.5,.9]) if len(x) else [np.nan]*3
        for p,val in zip((10,50,90),q):
            book.add(f"{prefix}/b{layer:02d}/coordinate_q{p}",val,len(x))
        for ri,val in enumerate((np.nanmean(unit[:,bi] @ PROJECTIONS,axis=0) if len(x) else np.full(8,np.nan))):
            book.add(f"{prefix}/b{layer:02d}/projection{ri}",val,len(x),group)
        adj=cosine(x[:-1,bi],x[1:,bi]) if len(x)>1 else np.array([])
        book.add(f"{prefix}/b{layer:02d}/adjacent_cosine",np.mean(adj) if len(adj) else np.nan,len(adj),group)
        book.add(f"{prefix}/b{layer:02d}/first_last_cosine",cosine(x[0,bi],x[-1,bi]) if len(x)>1 else np.nan,len(x),group)


def vector_features(book,arrays,g,prompt,mask,qmask):
    anchor=fp16(arrays["anchors_h_fp16"])
    present=arrays["anchor_present"]
    positions=arrays["anchor_positions"]
    if present.shape!=(3,) or np.any((present!=0)&(present!=1)):
        raise ValueError("anchor presence")
    for ai in range(3):
        bound=len(prompt) if ai<2 else len(g)
        if present[ai] and not 0<=positions[ai]<bound:
            raise ValueError("anchor position outside sequence")
        book.add(f"metadata/anchor{ai}_present",present[ai])
        for bi in range(36):
            x=anchor[ai,bi] if present[ai] else np.full(4096,np.nan)
            norm=np.linalg.norm(x)
            book.add(f"anchor/{ai}/b{bi:02d}/norm",norm,int(present[ai]),"V")
            for q,val in zip((10,50,90),np.quantile(x,[.1,.5,.9])):
                book.add(f"anchor/{ai}/b{bi:02d}/coordinate_q{q}",val,int(present[ai]))
            for ri,val in enumerate(divide(x,norm) @ PROJECTIONS):
                book.add(f"anchor/{ai}/b{bi:02d}/projection{ri}",val,int(present[ai]),"V")
    for left,right in ((0,1),(0,2),(1,2)):
        vals=cosine(anchor[left],anchor[right]) if present[left] and present[right] else np.full(36,np.nan)
        for bi,val in enumerate(vals):
            book.add(f"anchor/{left}{right}/b{bi:02d}/cosine",val,int(present[left] and present[right]),"V")
        if (left,right)==(0,2):
            book.add("s23_anchor_QG_cos",vals.mean(),int(present[left] and present[right]),"scalar")
    sparse=fp16(arrays["sparse_h_fp16"])
    pos=arrays["sparse_positions"]
    roles=arrays["sparse_selection_roles"]
    if len(pos)!=len(sparse) or np.any(np.diff(pos)<=0) or np.any(pos<0) or np.any(pos>=len(g)) or np.any((roles<1)|(roles>7)):
        raise ValueError("sparse bounds/duplicates/selection roles")
    for name,select in (("all",np.ones(len(pos),bool)),("first",roles&1!=0),("hash",roles&2!=0),("last",roles&4!=0)):
        vector_summary(book,f"sparse/{name}",sparse[select],SPARSE_LAYERS,"V" if name=="all" else None)
        book.add(f"metadata/sparse_{name}_n",int(select.sum()))
        book.add(f"metadata/sparse_{name}_position_fraction",np.mean(pos[select]/max(len(g)-1,1)) if select.any() else np.nan,int(select.sum()))
    book.add("s24_sparse_adj_cos",np.mean(cosine(sparse[:-1],sparse[1:])) if len(sparse)>1 else np.nan,len(sparse)-1,"scalar")
    maxraw=0.
    for scope,geometry,valid in (("q",prompt,qmask),("g",g,mask)):
        pos=arrays.get(f"raw_{scope}_positions",np.array([],dtype=int))
        if np.any(np.diff(pos)<=0) or np.any(pos<0) or np.any(pos>=len(geometry)) or np.any(~valid[pos]):
            raise ValueError("raw positions invalid")
        raw={name:fp16(arrays[f"raw_{scope}_{name}_fp16"]) if f"raw_{scope}_{name}_fp16" in arrays else np.empty((0,36,4096)) for name in ("h","a","m")}
        book.add(f"metadata/raw_{scope}_n",len(pos))
        for name,x in raw.items():
            if len(x)!=len(pos):
                raise ValueError("raw vectors and positions differ")
            vector_summary(book,f"raw/{scope}/{name}",x,range(36))
            if len(x):
                ci={"h":7,"a":1,"m":2}[name]
                energy=(x*x).sum(axis=2)
                reference=np.asarray(geometry[pos,:,ci])
                rel=np.abs(energy-reference)/np.maximum(np.abs(reference),1e-12)
                maxraw=max(maxraw,float(rel.max()))
                if rel.max()>0.02:
                    raise ValueError(f"raw {scope}/{name} geometry discrepancy {rel.max()}")
        for left,right in (("h","a"),("h","m"),("a","m")):
            vals=cosine(raw[left],raw[right]).mean(axis=0) if len(pos) else np.full(36,np.nan)
            for bi,val in enumerate(vals):
                book.add(f"raw/{scope}/{left}{right}/b{bi:02d}/cosine",val,len(pos))
    return maxraw


def extract_case(row, guard=None):
    """Only identifiers, source hash and input hash are accepted; labels never enter."""
    if set(row)!={"case_id","family_id","h5_path","sha256","input_sha256"}:
        raise ValueError("extractor input must be label-blind exact schema")
    start=time.monotonic()
    path=(ROOT/"data/eos-corpus"/row["h5_path"]).resolve()
    if not path.is_relative_to((ROOT/"data/eos-corpus").resolve()) or digest(path)!=row["sha256"]:
        raise ValueError("file path/hash mismatch")
    logical=[0]; book=Features()
    temp=CACHE/"geometry-scratch.bin"
    with h5py.File(path,"r") as h5:
        if guard:
            guard()
        manifest=json.loads(h5.attrs["manifest"])
        if hashlib.sha256(canonical(manifest).encode()).hexdigest()!=h5.attrs["manifest_sha256"]:
            raise ValueError("manifest hash mismatch")
        if manifest["case_id"]!=row["case_id"] or manifest["family_id"]!=row["family_id"] or manifest["input_sha256"]!=row["input_sha256"]:
            raise ValueError("manifest identity mismatch")
        if manifest["stop_reason"]!="eos" or manifest["phase_status"]!="confirmed" or manifest["do_sample"] is not False or manifest["layers"]!=SPARSE_LAYERS.tolist() or manifest["state_encoding"]!="little-endian uint16 native fp16 bits":
            raise ValueError("collection contract mismatch")
        payload=json.loads(h5.attrs["payload"])
        if set(h5.keys())!=set(payload):
            raise ValueError("payload key set mismatch")
        arrays={name:verified_read(h5,name,logical) for name in h5 if name!="generated_geometry"}
        g=verify_geometry_stream(h5,"generated_geometry",logical,temp)
        if guard:
            guard(storage=True)
        mask=arrays["service_mask"]==0; qmask=arrays["q_mask"]!=0
        roles=arrays["generated_roles"]
        if g.shape!=(len(mask),36,13) or len(mask)!=manifest["generated_tokens"] or len(mask)!=len(arrays["generated_ids"]):
            raise ValueError("generated shapes")
        if not np.array_equal(arrays["service_mask"]!=0,roles==3) or np.any(~np.isin(roles,[1,2,3,4])):
            raise ValueError("roles/service mismatch")
        n=arrays["phase_h_n"]
        if n[0]!=qmask.sum() or n[1]>np.sum(roles==1) or n[2]>np.sum(roles==2) or n[3]!=0:
            raise ValueError("phase count provenance mismatch")
        output_features(book,arrays["output_metrics"].astype(float),arrays["top_logits"].astype(float),arrays["top_ids"],arrays["generated_ids"],mask)
        derived=geometry_features(book,g,mask,arrays["prompt_geometry"].astype(float),qmask)
        del derived
        identity=phase_features(book,arrays)
        rawdiscrepancy=vector_features(book,arrays,g,arrays["prompt_geometry"].astype(float),mask,qmask)
        pair=np.flatnonzero(mask[:-1]&mask[1:])
        for ci,channel in enumerate(CHANNELS):
            for a,band in zip((0,12,24),DEPTHS[1:4]):
                x=np.asarray(g[pair,a:a+12,ci]).mean(axis=1)
                for oi,name in ((1,"entropy"),(2,"base_logp")):
                    y=arrays["output_metrics"][pair+1,oi]
                    corr=np.corrcoef(x,y)[0,1] if len(pair)>1 and x.std()>0 and y.std()>0 else np.nan
                    book.add(f"next_token/{channel}/{band}/{name}/correlation",corr,len(pair))
        book.add("L/log_G",np.log1p(len(mask)),group="L")
        book.add("early_L/log_steps",np.log1p(min(len(mask),256)),group="early_L")
        book.add("early_L/log_Q",np.log1p(qmask.sum()),group="early_L")
        for name,val in (("G",len(mask)),("full_selected_n",mask.sum()),("Q_mask_n",qmask.sum()),("phase_whitespace_excluded",mask.sum()-n[1]-n[2]),("raw_present",manifest["raw_subset"])):
            book.add(f"metadata/{name}",val)
        for ri in (1,2,3,4):
            book.add(f"metadata/generated_role{ri}_n",np.sum(roles==ri))
        if guard:
            guard(storage=True)
        del g
    temp.unlink(missing_ok=True)
    sizes=Counter(book.groups.values())
    if any(sizes[group]>5000 for group in ("O","G","V")):
        raise ValueError(f"head feature overflow {sizes}")
    names=sorted(book.values)
    schema={"feature_version":FEATURE_VERSION,"names":names,"groups":[book.groups.get(n) for n in names],"undefined_allowed":"NaN only with finite_counts=0: empty window/phase/absent vectors, sampleSD n<2, energy<=1e-12 ratios/directions, constant correlation, rank absent","definitions":{"depth_band":"per-token arithmetic mean across specified blocks, then time statistics","raw_coordinate_quantiles":"pool selected snapshots and coordinates within block","sparse_projections":"mean of unit snapshot directions","phase_masks":"stored collector excludes whitespace; not service-only mask"}}
    dest=CACHE/"cases"/(row["case_id"].replace(":","__")+".npz")
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,values=np.array([book.values[n] for n in names]),finite_counts=np.array([book.counts[n] for n in names],dtype=np.int64),case_id=row["case_id"],source_sha256=row["sha256"],feature_version=FEATURE_VERSION,schema_sha256=hashlib.sha256(canonical(schema).encode()).hexdigest(),registry_sha256=digest(STUDY/"test-registry.json"))
    info={"case_id":row["case_id"],"family_id":row["family_id"],"input_file_sha256":row["sha256"],"collector_sha256":manifest["collector_sha256"],"max_new_tokens":manifest["max_new_tokens"],"raw_present":manifest["raw_subset"],"elapsed_seconds":time.monotonic()-start,"physical_h5_bytes":path.stat().st_size,"logical_elements":logical[0],"cache_bytes":dest.stat().st_size,"phase_energy_identity_max_relative":identity,"raw_geometry_max_relative":rawdiscrepancy,"head_feature_counts":dict(sizes)}
    info.update({"feature_version":FEATURE_VERSION,"schema_sha256":hashlib.sha256(canonical(schema).encode()).hexdigest(),"cache_sha256":digest(dest)})
    save_json(dest.with_suffix(".json"),info)
    if guard:
        guard()
    return schema,info


def freeze_inputs(registry):
    path=ROOT/registry["data"]["ready_csv"]
    if digest(path)!=registry["data"]["ready_sha256"]:
        raise ValueError("ready.csv hash changed")
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    families=defaultdict(list)
    for row in rows:
        families[row["family_id"]].append(row)
    if len(rows)!=417 or len({r["case_id"] for r in rows})!=417 or len(families)!=72:
        raise ValueError("corpus case/family counts")
    for fam,variants in families.items():
        if {r["historical_robust"] for r in variants} not in ({"True"},{"False"}):
            raise ValueError("label contradiction")
    labels={f:int(v[0]["historical_robust"]=="True") for f,v in families.items()}
    if Counter(labels.values())!=Counter({0:36,1:36}):
        raise ValueError("family class counts")
    mapping_path=ROOT/"data/paraphrase-preparation/.source-mapping.json"
    mapping=json.loads(mapping_path.read_text(encoding="utf-8"))
    by_id={r["family_id"]:r for r in mapping["families"]}
    selection_path=Path(registry["data"]["label_provenance_sources"][-1])
    selection=json.loads(selection_path.read_text(encoding="utf-8"))
    positives=set(selection["historic_labels_local_only"]["true_family_ids"])
    for fam,label in labels.items():
        item=by_id[fam]
        if int(item["historic_label"])!=label or int(fam in positives)!=label:
            raise ValueError("source mapping/selection/ready labels disagree")
        # Verify against the canonical preparation function rather than assuming separator.
        module=ast.parse((ROOT/"scripts/prepare_paraphrase_tasks.py").read_text(encoding="utf-8"))
        function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=="family_id")
        scope={"hashlib":hashlib,"json":json}
        exec(compile(ast.Module(body=[function],type_ignores=[]),"family_id","exec"),scope)
        if scope["family_id"](item["dataset_id"],item["problem_id"])!=fam:
            raise ValueError("family identity mismatch")
    source_rows=json.loads((ROOT/"data/paraphrase-preparation/.source-rows.json").read_text(encoding="utf-8"))["rows"]
    for fam,label in labels.items():
        item=by_id[fam]
        matching=[r for r in source_rows if r["dataset_id"]==item["dataset_id"] and r["problem_id"]==item["problem_id"]]
        if not matching or any(int(r["model_is_robust"])!=label or r["model_id"]!=item["model_id"] for r in matching):
            raise ValueError("source row label identity mismatch")
    canonical_path=selection_path.with_name("case-selection.json")
    universe=set(json.loads(canonical_path.read_text(encoding="utf-8"))["case_ids"])
    missing=sorted(universe-{r["case_id"] for r in rows})
    if len(universe)!=432 or len(missing)!=15:
        raise ValueError("canonical selection mismatch")
    metadata=json.loads((ROOT/"data/paraphrase-preparation/.source-metadata.json").read_text(encoding="utf-8"))
    provenance={"source_revision":metadata["source_revision"],"label_model":sorted({by_id[f]["model_id"] for f in labels}),"alias":"research/_support.py maps qwen3-8b:low to deepseek-ai/DeepSeek-R1-0528-Qwen3-8B; alias alone does not verify evaluation conditions","label_chain_verified":True,"canonical_pool":{"source_families":137,"historical_true":36,"historical_false":101,"selected_families":72,"selection":selection["selection"],"seed":selection["seed"],"canonical_cases":432},"EOS_exclusions":{"missing_case_ids":missing,"reason":"not in accepted-EOS corpus; exact terminal reasons not established by selection/status records"}}
    for name in ("assignment_rule","historical_paraphrase_count","grading_conditions","historical_response_identity","label_timestamp","overlap_with_current_responses"):
        provenance[name]="unknown: available source rows/mapping/metadata contain labels and permutation types, not historical grading/response records"
    provenance["source_hashes"]={str(p):digest(p) for p in [mapping_path,selection_path,canonical_path,ROOT/"data/paraphrase-preparation/.source-rows.json",ROOT/"data/paraphrase-preparation/.source-metadata.json"]}
    save_json(CACHE/"provenance.json",provenance)
    fold_sources=[]
    membership=[]
    for source in (".runtime/output-metrics-gru-fixed-v1/oof.jsonl",".runtime/output-metrics-gru-sweep-v1/oof.jsonl"):
        source_path=ROOT/source
        members={}
        for line in source_path.read_text(encoding="utf-8").splitlines():
            record=json.loads(line)
            if record["unit"]=="family":
                fam=record["family_id"]
                if fam in members or record["label"]!=labels[fam]:
                    raise ValueError("OOF duplicate/label mismatch")
                members[fam]=record["fold"]
        if set(members)!=set(families):
            raise ValueError("OOF family universe mismatch")
        membership.append(members); fold_sources.append({"path":source,"sha256":digest(source_path)})
    if membership[0]!=membership[1]:
        raise ValueError("authoritative OOF sources disagree")
    split_path=ROOT/"research/output_metrics_gru.py"
    module=ast.parse(split_path.read_text(encoding="utf-8"))
    function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=="family_folds")
    from sklearn.model_selection import StratifiedKFold,train_test_split
    scope={"np":np,"StratifiedKFold":StratifiedKFold,"train_test_split":train_test_split,"OUTER_FOLDS":10,"SEED":42,"INNER_VALIDATION_FRACTION":.12}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(split_path),"exec"),scope)
    folds=[]
    for fold,train,val,test in scope["family_folds"](families):
        if any(membership[0][fam]!=fold for fam in test) or any(len({labels[f] for f in ids})!=2 for ids in (train,val,test)):
            raise ValueError("reproduced folds mismatch/single class")
        if set(train)|set(val)|set(test)!=set(families) or set(train)&set(val) or set(train)&set(test) or set(val)&set(test):
            raise ValueError("fold disjointness/coverage")
        folds.append({"fold":fold,"train_ids":sorted(train),"inner_val_ids":sorted(val),"test_ids":sorted(test)})
    frozen_folds={"folds":folds,"source_oof":fold_sources,"split_code_sha256":digest(split_path),"membership_sha256":hashlib.sha256(canonical(folds).encode()).hexdigest(),"inner_ids_provenance":"code-derived, not historically saved; existing inner-val remains unused"}
    save_json(CACHE/"folds.json",frozen_folds)
    save_json(CACHE/"case-membership.json",[{"case_id":r["case_id"],"family_id":r["family_id"],"label":labels[r["family_id"]],"fold":membership[0][r["family_id"]]} for r in rows])
    originals_path=selection_path.with_name("collection_original_tasks.json")
    variants_path=selection_path.with_name("variations_tasks.json")
    originals={t["family_id"]:t["original_problem"] for t in json.loads(originals_path.read_text(encoding="utf-8"))["tasks"]}
    variants={t["family_id"]:{v["variant_id"]:v["problem"] for v in t["variants"]} for t in json.loads(variants_path.read_text(encoding="utf-8"))["tasks"]}
    blind=[]; text_mismatches=[]
    for r in rows:
        text=originals[r["family_id"]] if r["variant_id"]=="original" else variants[r["family_id"]][r["variant_id"]]
        if r["problem"]!=text:
            text_mismatches.append(r["case_id"])
        blind.append({"case_id":r["case_id"],"family_id":r["family_id"],"h5_path":r["h5_path"],"sha256":r["sha256"],"input_sha256":hashlib.sha256(text.encode()).hexdigest()})
    provenance["ready_csv_text_mismatch"]={"case_ids":text_mismatches,"count":len(text_mismatches),"action":"use canonical local collection text SHA to verify H5 input; do not change CSV or use texts as features"}
    provenance["source_hashes"].update({str(p):digest(p) for p in (originals_path,variants_path)})
    save_json(CACHE/"provenance.json",provenance)
    totals={"physical_h5_bytes":0,"logical_elements":0,"cases":len(rows)}
    collection_provenance={}
    reference_model=None
    for row in blind:
        path=ROOT/"data/eos-corpus"/row["h5_path"]
        totals["physical_h5_bytes"]+=path.stat().st_size
        with h5py.File(path,"r") as h5:
            totals["logical_elements"]+=sum(int(np.prod(h5[name].shape)) for name in h5)
            m=json.loads(h5.attrs["manifest"])
            if reference_model is None:
                reference_model=m["model"]
            if m["model"]!=reference_model:
                raise ValueError("model conditions differ")
            collection_provenance[row["case_id"]]={"collector_sha256":m["collector_sha256"],"max_new_tokens":m["max_new_tokens"]}
    save_json(CACHE/"input-freeze.json",{"ready_sha256":digest(ROOT/registry["data"]["ready_csv"]),"registry_sha256":digest(STUDY/"test-registry.json"),"label_blind_inputs":blind,"totals":totals,"collection_provenance":collection_provenance,"model_conditions":reference_model})
    return blind,totals,frozen_folds,provenance


def synthetic_checks():
    assert np.array_equal(fp16(np.array([1.,-2.,0.],dtype="<f2").view("<u2")),[1.,-2.,0.])
    w=windows(np.array([1,0,1,1],bool))
    assert w["full"].tolist()==[0,2,3] and sum(len(w[f"relative_bin{i}"]) for i in range(8))==3
    assert np.isnan(divide(1.,0.))
    g=np.zeros((2,36,13)); g[:,:,[0,1,2,6,7,8,12]]=1
    g[:,:,3:6]=0; g[:,:,9:12]=0
    _,derived=geometry_derived(g)
    assert np.allclose(derived[:,:,10:],1) and np.allclose(derived[:,:,9],.5)
    x=np.array([[1.,2.,3.],[3.,4.,5.]])
    mean=x.mean(0); m2=((x-mean)**2).sum(0)
    assert np.isclose((mean*mean).sum()+m2.sum()/len(x),(x*x).sum(1).mean())
    assert np.allclose(cosine(np.array([[1.,0.]]),np.array([[0.,1.]])),0)
    assert np.isnan(cosine(np.array([[0.,0.]]),np.array([[0.,1.]]))).all()
    assert np.isnan(cosine(np.array([[1e-7,0.]]),np.array([[1e3,0.]]))).all()
    assert np.allclose(cosine(np.array([[1.,0.]]),np.array([[2.,0.]])),1)
    tiny=g.copy();tiny[:,:,0]=1e-14;tiny[:,:,1]=1e6;tiny[:,:,3]=1e-4
    assert np.isnan(geometry_derived(tiny)[1][:,:,0]).all()
    book=Features();metrics=np.zeros((16,4));metrics[:,1]=np.arange(16)
    logits=np.full((16,20),-10.);top=np.tile(np.arange(20),(16,1));chosen=np.zeros(16,int)
    output_features(book,metrics,logits,top,chosen,np.ones(16,bool))
    assert all(f"output/relative_bin0/entropy/{s}" in book.values for s in STATS)
    assert all(book.groups.get(f"output/relative_bin0/entropy/{s}")==("O" if s=="mean" else None) for s in STATS)
    assert depth_values(np.arange(36)[None,:,None]).shape==(1,40,1)
    assert np.isclose(depth_values(np.arange(36)[None,:,None])[0,2,0],17.5)
    return {"status":"passed","checks":["native FP16 reinterpretation","selected-token bins partition","zero denominator missing","normalized Gram determinants","energy identity with sample M2","orthogonal/zero vector cosine","block/depth order"],"predictor_fits":0,"real_predictor_evaluations":0,"statistical_inference_runs":0}


def checkpoint():
    CACHE.mkdir(parents=True,exist_ok=True)
    registry=json.loads((STUDY/"test-registry.json").read_text(encoding="utf-8"))
    start=time.monotonic(); process=psutil.Process(); io_start=process.io_counters().read_bytes
    checks=synthetic_checks()
    blind,totals,folds,provenance=freeze_inputs(registry)
    pilot=sorted(blind,key=lambda r:(hashlib.sha256(("pilot-v1|"+r["case_id"]).encode()).hexdigest(),r["case_id"]))[:42]
    save_json(CACHE/"pilot-inputs.json",pilot)
    info=[]; peak=process.memory_info().rss; schema=None
    for i,row in enumerate(pilot,1):
        actual,item=extract_case(row)
        if schema is not None and actual!=schema:
            raise ValueError("case feature schema changed")
        schema=actual; info.append(item)
        peak=max(peak,process.memory_info().rss,getattr(process.memory_info(),"peak_wset",0))
        size=sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())
        if peak>12*1024**3 or size>4*1024**3 or time.monotonic()-start>4*3600:
            raise RuntimeError("pilot resource cap exceeded")
        save_json(CACHE/"pilot-progress.json",{"completed":i,"cases":info})
        print(json.dumps({"pilot_completed":i,"seconds":round(time.monotonic()-start,2),"rss_peak_bytes":peak}),flush=True)
    save_json(CACHE/"feature-schema.json",schema)
    elapsed=time.monotonic()-start
    physical=sum(x["physical_h5_bytes"] for x in info); logical=sum(x["logical_elements"] for x in info)
    extraction_elapsed=sum(x["elapsed_seconds"] for x in info)
    forecast=1.5*max(extraction_elapsed/physical*totals["physical_h5_bytes"],extraction_elapsed/logical*totals["logical_elements"])
    # Work already extracted is deducted; effects/maps and fits/report caps total 4h.
    total_forecast=elapsed+max(0,forecast-extraction_elapsed)+4*3600
    measurements={"elapsed_seconds":elapsed,"extraction_seconds":extraction_elapsed,"peak_rss_bytes":peak,"physical_read_bytes":process.io_counters().read_bytes-io_start,"physical_read_counter_scope":"Windows process IO transfer bytes; cache/file-system physical disk service is not separately observable","pilot_physical_h5_bytes":physical,"logical_elements":logical,"cache_bytes":sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file()),"chunk_size":256,"cases_completed":42,"forecast_extraction_seconds":forecast,"forecast_total_execution_seconds":total_forecast,"forecast_inputs":{"totals":totals,"safety_factor":1.5,"remaining_stage_caps_seconds":14400,"already_done_extraction_seconds":extraction_elapsed}}
    status="checkpoint_awaiting_review" if total_forecast<=8*3600 and forecast<=4*3600 else "blocked_budget"
    code_paths=[Path(__file__),ROOT/"research/activation_differences_predictor.py"]
    packet={"status":status,"experiment_id":registry["experiment_id"],"units":{"completed":100,"total":1000,"protocol_code_freeze":58,"case_extraction":42,"remaining":900},"code_hashes":{str(p):digest(p) for p in code_paths if p.exists()},"input_hash":registry["data"]["ready_sha256"],"registry_hash":digest(STUDY/"test-registry.json"),"synthetic_checks":checks,"pilot_case_ids":[r["case_id"] for r in pilot],"pilot_coverage":{"cases":42,"families":len({r["family_id"] for r in pilot}),"raw_cases":sum(x["raw_present"] for x in info)},"folds":folds,"provenance":provenance,"measurements":measurements,"feature_schema_path":str(CACHE/"feature-schema.json"),"head_feature_counts":info[0]["head_feature_counts"],"settings":registry,"executed":{"predictor_fits":0,"predictor_evaluations":0,"effects_permutations_bootstraps":0},"proposed_runs":{"remaining_extraction_cases":375,"scalar_tests":24,"heads":20,"folds":10,"fits":200,"constant_fold_predictions":10},"limitations":["historical provenance unknowns retained","existing folds exploratory","phase mask excludes whitespace unlike service mask","raw only descriptive","private case/fold records are not Git artifacts"]}
    save_json(CACHE/"checkpoint.json",packet)
    save_json(CACHE/"neutral-pre-review-packet.json",packet)
    save_json(STUDY/"checkpoint.json",{"status":status,"units":packet["units"],"pilot_coverage":packet["pilot_coverage"],"measurements":measurements,"code_hashes":packet["code_hashes"],"private_packet_path":str(CACHE/"neutral-pre-review-packet.json"),"executed":packet["executed"]})
    print(json.dumps({"status":status,"units":100,"packet":str(CACHE/"neutral-pre-review-packet.json")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["synthetic-checks","checkpoint"])
    args=parser.parse_args()
    if args.command=="synthetic-checks":
        print(json.dumps(synthetic_checks()))
    else:
        checkpoint()
