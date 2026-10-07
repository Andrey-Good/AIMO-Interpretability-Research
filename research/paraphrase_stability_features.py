"""Label-blind within-paraphrase summaries; axes are family/view/phase/block/h."""
from __future__ import annotations
from research.paraphrase_stability__support import CACHE,SOURCE,FREEZE_SHA,Guard,digest,read,save,snapshot
from collections import Counter,defaultdict
from itertools import combinations
import math
import time
import numpy as np

PHASES=('Q','R','A')
BANDS=('early','middle','late','all')
METRICS=('cosine_distance','log_norm_variance','trace_per_coordinate','axis_concentration','effective_rank')
DIMENSION=4096
EPS_NORM=1e-12

def from_grams(raw, centered, dimension):
    """Unbiased covariance from a small Gram; each unordered pair counts once."""
    raw=np.asarray(raw,dtype=np.float64); centered=np.asarray(centered,dtype=np.float64)
    if raw.shape!=centered.shape or raw.shape[-1]!=raw.shape[-2] or raw.shape[-1]<2 or dimension<1:
        raise ValueError('Invalid Gram/dimension')
    m=raw.shape[-1]; diag=np.diagonal(raw,axis1=-2,axis2=-1)
    if not np.isfinite(raw).all() or not np.isfinite(centered).all() or np.any(diag<0):
        raise ValueError('Nonfinite/negative Gram input')
    norms=np.sqrt(diag); direction_ok=(norms>EPS_NORM).all(axis=-1)
    denominator=norms[..., :,None]*norms[...,None,:]
    cosine=np.divide(raw,denominator,out=np.zeros_like(raw),where=denominator>EPS_NORM**2)
    a,b=np.triu_indices(m,k=1)
    distance=(1-np.clip(cosine[...,a,b],-1,1)).mean(axis=-1)
    distance=np.where(direction_ok,distance,np.nan)
    lognorm=np.log(np.maximum(norms,EPS_NORM))
    logvar=np.where(direction_ok,lognorm.var(axis=-1,ddof=1),np.nan)
    # Centering a Gram already made from family-centered vectors is stable:
    # subsets are centered again, without subtracting large common activation energy.
    h=np.eye(m)-np.ones((m,m))/m
    covariance=h@centered@h/(m-1)
    covariance=(covariance+np.swapaxes(covariance,-1,-2))/2
    eigen=np.linalg.eigvalsh(covariance)
    tolerance=np.maximum(np.max(np.abs(eigen),axis=-1),1e-30)*1e-9
    if np.any(eigen[...,0]<-tolerance): raise ValueError('Substantially negative covariance eigenvalue')
    eigen=np.maximum(eigen,0); trace=eigen.sum(axis=-1)
    nonzero=trace>1e-24
    concentration=np.divide(eigen[...,-1],trace,out=np.full_like(trace,np.nan),where=nonzero)
    rank=np.divide(trace**2,(eigen**2).sum(axis=-1),out=np.full_like(trace,np.nan),where=nonzero)
    return np.stack((distance,logvar,trace/dimension,concentration,rank),axis=-1)

def family_measures(x):
    """x:[views,36,4096]; return all-view and exact average of all 3-view subsets."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[0]<3 or x.shape[1]<1 or x.shape[2]<1 or not np.isfinite(x).all():
        raise ValueError('Need >=3 finite views with shared block/h axes')
    v=np.moveaxis(x,0,1); residual=v-v.mean(axis=1,keepdims=True)
    raw=v@np.swapaxes(v,-1,-2); centered=residual@np.swapaxes(residual,-1,-2)
    full=from_grams(raw,centered,x.shape[2])
    subsets=np.array(list(combinations(range(x.shape[0]),3)),dtype=int)
    # [blocks, subsets, 3, 3], preserving family equal mass regardless of subset count.
    r=raw[:,subsets[:,:,None],subsets[:,None,:]]
    c=centered[:,subsets[:,:,None],subsets[:,None,:]]
    subset_values=from_grams(r,c,x.shape[2])
    valid=np.isfinite(subset_values); count=valid.sum(axis=1)
    matched=np.divide(np.where(valid,subset_values,0).sum(axis=1),count,
        out=np.full(full.shape,np.nan),where=count>0)
    # A matched metric is undefined if any triple is undefined; no silent subsetting.
    matched[count!=len(subsets)]=np.nan
    return full,matched,dict(views=len(x),unordered_pairs=math.comb(len(x),2),three_subsets=len(subsets))

def band_means(layer_values):
    if layer_values.shape!=(3,36,5): raise ValueError('Unexpected phase/block/metric axes')
    return np.stack([layer_values[:,start:end].mean(axis=1) for start,end in ((0,12),(12,24),(24,36),(0,36))],axis=1)

def family_groups(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r['family_id']].append((i,r))
    if any(len({r['case_id'] for _,r in cases})!=len(cases) for cases in groups.values()):
        raise ValueError('Duplicate family view ID')
    if any(len(cases)<3 for cases in groups.values()): raise ValueError('A family has fewer than3 frozen views')
    return {f:sorted(cases,key=lambda pair:pair[1]['case_id']) for f,cases in sorted(groups.items())}

def prepare(allowance=3600):
    guard=Guard(allowance); CACHE.mkdir(parents=True,exist_ok=True)
    if (CACHE/'preparation-receipt.json').exists(): raise RuntimeError('Prepared study already exists; never overwrite it silently')
    frozen=snapshot(); rows=frozen['rows']; groups=family_groups(rows)
    receipt_path=SOURCE/'preparation-receipt.json'; old=read(receipt_path)
    if old['input_freeze_sha256']!=FREEZE_SHA or old['cases']!=426 or old['families']!=72:
        raise ValueError('Existing phase cache receipt uses another frozen corpus')
    input_names=('phase_h_mean.npy','phase_h_n.npy','prompt_counts.npy')
    hashes={}
    file_stats={name:(SOURCE/name).stat() for name in input_names}
    for name in input_names:
        hashes[name]=digest(SOURCE/name,guard)
        if hashes[name]!=old['array_sha256'][name]: raise ValueError('Existing cache SHA differs from prepared receipt: '+name)
    mean=np.load(SOURCE/'phase_h_mean.npy',mmap_mode='r')
    counts=np.load(SOURCE/'phase_h_n.npy',mmap_mode='r')
    prompt=np.load(SOURCE/'prompt_counts.npy',mmap_mode='r')
    if mean.shape!=(426,4,36,DIMENSION) or mean.dtype!=np.float32 or counts.shape!=(426,4) or prompt.shape!=(426,):
        raise ValueError('Existing summary cache shape/dtype changed')
    if np.any(counts<0) or np.any(prompt<1): raise ValueError('Invalid phase/prompt counts')
    all_values=[]; matched_values=[]; metadata=[]; controls=[]; phase_missing=[]
    intersection=None; started_extract=time.monotonic()
    for family,cases in groups.items():
        guard.check(); indices=[i for i,_ in cases]; case_rows=[r for _,r in cases]
        variants={r['case_id'].rsplit(':',1)[1] for r in case_rows}
        intersection=variants if intersection is None else intersection&variants
        tensors=np.asarray(mean[indices,:3],dtype=np.float64)
        if not np.isfinite(tensors).all(): raise ValueError('Nonfinite actual phase mean')
        full=np.full((3,36,5),np.nan); matched=full.copy(); n=counts[indices,:3]
        for p in range(3):
            if np.all(n[:,p]>0):
                full[p],matched[p],_=family_measures(tensors[:,p])
        all_values.append(band_means(full)); matched_values.append(band_means(matched))
        gen=np.array([int(r['generated_tokens']) for r in case_rows],dtype=np.float64)
        length=np.column_stack((prompt[indices],gen,n))
        logs=np.log1p(length.astype(np.float64))
        controls.append(np.r_[len(cases),logs.mean(0),logs.var(0,ddof=1)])
        phase_missing.append((n<=0).sum(axis=0).tolist())
        metadata.append(dict(family_id=family,case_ids=[r['case_id'] for r in case_rows],variant_ids=sorted(variants),
            case_count=len(cases),unordered_pairs=math.comb(len(cases),2),three_subsets=math.comb(len(cases),3),
            original_present='original' in variants,outer_fold=next(k+1 for k,fold in enumerate(frozen['folds']) if family in fold['test'])))
        del tensors
        time.sleep(.02)
    for name,stat in file_stats.items():
        current=(SOURCE/name).stat()
        if (current.st_size,current.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns): raise ValueError('Read-only input changed during preparation')
    labels=np.array([frozen['family_labels'][f] for f in groups],dtype=np.int8)
    np.savez(CACHE/'family-features.npz',all_views=np.array(all_values),matched_three=np.array(matched_values),
             controls=np.array(controls),phase_missing=np.array(phase_missing),family_ids=np.array(list(groups)))
    save(CACHE/'family-map.json',dict(families=metadata,labels=labels.tolist(),frozen_folds=frozen['folds']))
    schema=dict(phases=PHASES,bands=BANDS,metrics=METRICS,shape=[72,3,4,5],dimension=DIMENSION,
        controls=['view_count','mean_log1p_prompt_length','mean_log1p_generated_length','mean_log1p_Q_count',
                  'mean_log1p_R_count','mean_log1p_A_count','var_log1p_prompt_length','var_log1p_generated_length',
                  'var_log1p_Q_count','var_log1p_R_count','var_log1p_A_count'],
        missing='If any family view has an empty phase, entire family-phase metrics are undefined; zero norms invalidate cosine/lognorm; zero scatter invalidates concentration/effective rank; no imputation.',
        matched_three='Exact uniform mean over all unordered 3-view subsets within each family; metric undefined if any subset is undefined; no independent subset samples.')
    save(CACHE/'feature-schema.json',schema)
    resource=guard.receipt()
    result=dict(status='prepared_labelblind_no_group_statistics',cases=426,families=72,outer_folds=10,
        input_freeze_sha256=FREEZE_SHA,source_cache_path=str(SOURCE),source_receipt_sha256=digest(receipt_path),
        actual_source_arrays_sha256=hashes,source_arrays_verified_once=True,source_bytes_read_for_single_SHA=sum(s.st_size for s in file_stats.values()),
        family_size_distribution=dict(Counter(len(cases) for cases in groups.values())),common_variant_ids=sorted(intersection),
        families_without_original=sum(not item['original_present'] for item in metadata),
        phase_missing_case_counts=np.array(phase_missing).sum(0).tolist(),
        nonfinite_family_metric_cells=int(np.count_nonzero(~np.isfinite(all_values))),
        private_feature_table_bytes=(CACHE/'family-features.npz').stat().st_size,
        extraction_seconds=time.monotonic()-started_extract,resource=resource,
        cpu_only=True,one_BLAS_thread=True,process_priority='below_normal',gpu_calls=0,LLM_calls=0,
        predictor_fits=0,label_group_estimates=0,permutations=0,bootstraps=0)
    save(CACHE/'preparation-receipt.json',result)
    return result
