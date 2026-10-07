"""Three predeclared exploratory association checks, gated separately from GPU fits."""
from __future__ import annotations
from research.paraphrase_stability__support import CACHE,STUDY,SOURCE,FREEZE_SHA,WALL_CAP,Guard,code_hashes,digest,low_priority,read,require_pre_gate,save,supervise
from research.paraphrase_stability_features import PHASES,BANDS,METRICS,prepare
import argparse
import time
import numpy as np

SEED=20261007
PERMUTATIONS=5000
BOOTSTRAPS=2000

def feature_matrix(values):
    """3 primary plus63 secondary, no learned projections or feature search."""
    values=np.asarray(values)
    if values.ndim!=4 or values.shape[1:]!=(3,4,5): raise ValueError('Wrong family/phase/band/metric shape')
    columns=[values[:,1,3,0],values[:,1,3,0]-values[:,0,3,0],values[:,1,3,3]]
    names=['primary/R/all/cosine_distance','primary/R_minus_Q/all/cosine_distance','primary/R/all/axis_concentration']
    for p,phase in enumerate(PHASES):
        for b,band in enumerate(BANDS[:3]):
            for k,metric in enumerate(METRICS[:3]):
                columns.append(values[:,p,b,k]); names.append('secondary/'+phase+'/'+band+'/'+metric)
    for p,phase in ((1,'R'),(2,'A')):
        for b,band in enumerate(BANDS[:3]):
            for k,metric in enumerate(METRICS[:3]):
                columns.append(values[:,p,b,k]-values[:,0,b,k]); names.append('secondary/'+phase+'_minus_Q/'+band+'/'+metric)
    for p,phase in enumerate(PHASES):
        for b,band in enumerate(BANDS[:3]):
            for k,metric in enumerate(METRICS[3:],start=3):
                columns.append(values[:,p,b,k]); names.append('secondary/'+phase+'/'+band+'/'+metric)
    if len(names)!=66 or len(set(names))!=66: raise ValueError('Unexpected fixed multiplicity')
    return np.column_stack(columns),names

def difference(x,labels):
    x=np.asarray(x,dtype=np.float64); labels=np.asarray(labels,dtype=np.int8)
    if x.ndim!=2 or labels.shape!=(len(x),) or set(labels.tolist())!={0,1}: raise ValueError('Need two classes of whole families')
    return x[labels==0].mean(axis=0)-x[labels==1].mean(axis=0)

def holm(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=1 or np.any((p<0)|(p>1)) or not np.isfinite(p).all(): raise ValueError('Invalid probability vector')
    order=np.argsort(p,kind='stable'); adjusted=np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))
    out=np.empty_like(p); out[order]=np.minimum(adjusted,1)
    return out

def permutation_test(x,labels,repetitions=PERMUTATIONS,seed=SEED,guard=None):
    """Whole-family label exchangeability null; unconditional association, two-sided."""
    x=np.asarray(x,dtype=np.float64); labels=np.asarray(labels,dtype=np.int8)
    if repetitions<1: raise ValueError('Need at least one permutation')
    eligible=np.isfinite(x).all(axis=0); clean=np.where(np.isfinite(x),x,0)
    observed=difference(clean,labels); exceed=np.zeros(x.shape[1],dtype=np.int64)
    rng=np.random.default_rng(seed); n0=(labels==0).sum(); n1=(labels==1).sum()
    for start in range(0,repetitions,128):
        if guard: guard.check()
        m=min(128,repetitions-start)
        shuffled=labels[np.argsort(rng.random((m,len(labels))),axis=1)]
        weights=(shuffled==0)/n0-(shuffled==1)/n1
        scores=weights@clean
        exceed+=(np.abs(scores)>=np.abs(observed)[None,:]-1e-14).sum(axis=0)
    p=(exceed+1)/(repetitions+1)
    # Missing columns retain multiplicity as p=1 but have no inferential result.
    p=np.where(eligible,p,1.0); observed=np.where(eligible,observed,np.nan)
    return observed,p,eligible

def bootstrap_difference(x,labels,repetitions=BOOTSTRAPS,seed=SEED+1,guard=None):
    """Class-stratified whole-family bootstrap; fixed cached feature estimates."""
    x=np.asarray(x,dtype=np.float64); labels=np.asarray(labels,dtype=np.int8)
    if repetitions<1: raise ValueError('Need at least one bootstrap')
    difference(x,labels)
    eligible=np.isfinite(x).all(axis=0); clean=np.where(np.isfinite(x),x,0)
    a=clean[labels==0]; b=clean[labels==1]; rng=np.random.default_rng(seed)
    draws=np.empty((repetitions,x.shape[1]),dtype=np.float64)
    for start in range(0,repetitions,128):
        if guard: guard.check()
        m=min(128,repetitions-start)
        ia=rng.integers(len(a),size=(m,len(a))); ib=rng.integers(len(b),size=(m,len(b)))
        draws[start:start+m]=a[ia].mean(axis=1)-b[ib].mean(axis=1)
    intervals=np.quantile(draws,[.025,.975],axis=0).T
    intervals[~eligible]=np.nan
    return intervals

def benchmark():
    """Synthetic timing only; no actual labels or family feature comparisons."""
    rng=np.random.default_rng(17); x=rng.normal(size=(72,66)); labels=np.tile([0,1],36)
    started=time.monotonic()
    permutation_test(x,labels,repetitions=500,seed=17)
    permutation_seconds=time.monotonic()-started
    started=time.monotonic()
    bootstrap_difference(x,labels,repetitions=200,seed=18)
    bootstrap_seconds=time.monotonic()-started
    return dict(synthetic_families=72,synthetic_features=66,permutations_measured=500,bootstraps_measured=200,
        permutation_seconds=permutation_seconds,bootstrap_seconds=bootstrap_seconds,
        conservative_actual_inference_seconds=5*(permutation_seconds*10+bootstrap_seconds*20)+30,
        actual_group_statistics_executed=0)

def make_pre_packet():
    receipt=read(CACHE/'preparation-receipt.json'); tests=read(CACHE/'test-receipt.json')
    if not tests.get('passed'): raise RuntimeError('Targeted tests have not passed')
    arrays=np.load(CACHE/'family-features.npz',allow_pickle=False)
    _,names=feature_matrix(arrays['all_views']); arrays.close()
    timing=benchmark(); save(CACHE/'synthetic-timing.json',timing)
    packet=dict(status='neutral_PRE_ready_no_actual_group_statistics',experiment_id='paraphrase-activation-stability-v1',
        question='Do within-family changes of Q/R/A mean h across paraphrases differ by historical robustness label?',
        data=dict(cases=426,families=72,labels=[36,36],historical_outer_folds=10,input_freeze_sha256=FREEZE_SHA,
            family_size_distribution=receipt['family_size_distribution'],common_variant_ids=receipt['common_variant_ids'],
            families_without_original=receipt['families_without_original'],phase_missing_case_counts=receipt['phase_missing_case_counts'],
            summary_semantics='One stored mean vector per case, Q/R/A phase and decoder block; all36 blocks x4096 coordinates. Not full token h and not phase token variance.',
            source_cache_path=str(SOURCE),source_receipt_sha256=receipt['source_receipt_sha256'],
            actual_source_arrays_sha256=receipt['actual_source_arrays_sha256']),
        code_sha256=code_hashes(),
        private_prepared_files_sha256={name:digest(CACHE/name) for name in
            ('family-features.npz','family-map.json','feature-schema.json','preparation-receipt.json','test-receipt.json')},
        measurements=dict(pairwise_cosine='Mean over all unordered view pairs of 1-cos(raw phase mean h). Family remains one observation.',
            amplitude='Unbiased sample variance of natural log L2 norm across views.',
            dispersion='Trace of unbiased within-family centered covariance divided by4096.',
            sensitivity='R-minus-Q and A-minus-Q differences of corresponding phase dispersions; association, not causal sensitivity.',
            axis='Small centered view Gram eigenvalues: lambda_max/trace and participation effective rank trace^2/sum(lambda^2). Unsigned, no common signed direction claim.',
            bands='Compute scalar metrics separately for every block; then equal mean over blocks1–12,13–24,25–36; all36 for three primaries.',
            matched_three='No common3 IDs exist. ALLn is primary; exact mean over every unordered3-subset in each family is a fixed-count robustness check. No dropping families or subset selection by labels.',
            missing=read(CACHE/'feature-schema.json')['missing']),
        statistics=dict(unit='whole family',family_weights='equal72',effect='mean nonrobust minus mean robust',
            primary_names=names[:3],secondary_names=names[3:],primary_count=3,secondary_count=63,total_tests=66,
            permutations=PERMUTATIONS,permutation_seed=SEED,
            permutation_null='Unconditional historical-label exchangeability across72 families, preserving36/36. No conditional/causal/randomized-treatment claim.',
            multiplicity='Holm across all66 predeclared ALLn tests; undefined columns retained as p1 in correction, explicitly inconclusive.',
            bootstrap=dict(repetitions=BOOTSTRAPS,seed=SEED+1,method='Class-stratified resampling of whole families; pointwise95% percentile CI conditional on fixed feature estimates; no refit/LLM/within-family uncertainty.'),
            matched_three_inference='Effects and paired-seed whole-family bootstrap CIs only, no extra p-values or search; count dependence flagged if signs differ.',
            complete_case_rule='Test a metric only if it is finite for all72 families. Otherwise publish missing counts and no p-value; never silently reduce independent N.'),
        controls=dict(saved=['family view_count','prompt/generated lengths','Q/R/A phase counts','length/count log means and sample variances','missing phases','variant-ID coverage'],
            interpretation='Summarize controls by historical label after gate. ALLn axis concentration depends on n/rank; interpret alongside fixed3. Semantic style categories unavailable; IDs are not verified style labels.',
            adjusted_analysis='No fitted residualization, PCA across families, global centering, regression adjustment or predictors in this stage. Optional nested train-only work would require a later decision/review.'),
        resources=dict(cpu_only=True,LLM_calls=0,GPU_calls=0,torch_import=False,BLAS_threads=1,process_priority='below_normal',
            maximum_process_bytes=2*1024**3,independent_total_CPU_wall_seconds=WALL_CAP,
            preparation=receipt['resource'],remaining_run_wall_seconds=WALL_CAP-receipt['resource']['seconds'],
            hard_child_supervisor=True,cancel_file=str(CACHE/'CANCEL'),synthetic_forecast=timing,
            storage='Read-only original phase caches; no large cache copies; tiny private feature/family-map files only; no shared GPU budget or control files.'),
        authorization='Actual association/permutation/bootstrap execution requires ROOT gate tied to this packet SHA, fresh independent PRE approval and remarks delivered to user. No continuation to probes/integration.',
        limitations=['Historical label assignment/grading conditions and overlap with current responses unknown.',
            'Historical cohort already explored; repeated model/feature studies make this exploratory, not a pristine final test.',
            'Lower representation dispersion is not necessary for answer robustness; changes may be useful alternative reasoning paths.',
            'Phase means hide token trajectories; no same-token-index alignment claim.',
            'Grouped features require multiple paraphrase runs and cannot directly serve a one-input challenge predictor.',
            'No correctness or answer-string agreement used as activation features; potential shared measurement must be checked before prediction claims.',
            'New209/836 text catalog has no collected variant activations under its current original-only large-activation contract.'],
        executed=dict(label_group_estimates=0,predictor_fits=0,actual_permutations=0,actual_bootstraps=0),targeted_tests=tests)
    save(CACHE/'neutral-pre-review-packet.json',packet)
    return dict(status=packet['status'],path=str(CACHE/'neutral-pre-review-packet.json'),sha256=digest(CACHE/'neutral-pre-review-packet.json'),
                preparation_seconds=receipt['resource']['seconds'],forecast_seconds=timing['conservative_actual_inference_seconds'])

def nullable(value):
    return float(value) if np.isfinite(value) else None

def run(gate,allowance):
    packet,_=require_pre_gate(gate); guard=Guard(allowance)
    if (CACHE/'statistical-results.json').exists(): raise RuntimeError('A result already exists; no silent rerun/tuning')
    with np.load(CACHE/'family-features.npz',allow_pickle=False) as arrays:
        x,names=feature_matrix(arrays['all_views']); matched,_=feature_matrix(arrays['matched_three'])
        controls=arrays['controls'].copy()
    membership=read(CACHE/'family-map.json'); labels=np.array(membership['labels'],dtype=np.int8)
    effects,p,eligible=permutation_test(x,labels,guard=guard)
    intervals=bootstrap_difference(x,labels,guard=guard)
    matched_effect=difference(matched,labels)
    matched_ci=bootstrap_difference(matched,labels,repetitions=BOOTSTRAPS,seed=SEED+1,guard=guard)
    adjusted=holm(p); results=[]
    for k,name in enumerate(names):
        results.append(dict(name=name,independent_families=72,inference_eligible=bool(eligible[k]),
            missing_families=int((~np.isfinite(x[:,k])).sum()),
            mean_nonrobust=nullable(x[labels==0,k].mean()),mean_robust=nullable(x[labels==1,k].mean()),
            difference_nonrobust_minus_robust=nullable(effects[k]),pointwise_CI95=[nullable(v) for v in intervals[k]],
            permutation_p=nullable(p[k]) if eligible[k] else None,Holm_p_all66=nullable(adjusted[k]) if eligible[k] else None,
            matched_three_difference=nullable(matched_effect[k]),matched_three_pointwise_CI95=[nullable(v) for v in matched_ci[k]],
            count_matched_sign_agrees=bool(effects[k]*matched_effect[k]>=0) if np.isfinite(effects[k]*matched_effect[k]) else None))
    resource=guard.receipt(); primary=results[:3]
    flags=[r['name'] for r in primary if r['inference_eligible'] and r['Holm_p_all66']<.05 and r['count_matched_sign_agrees']]
    output=dict(status='awaiting_different_fresh_POST_and_user_remarks',experiment_id=packet['experiment_id'],
        neutral_PRE_sha256=digest(CACHE/'neutral-pre-review-packet.json'),fresh_PRE_gate_sha256=digest(gate),
        cases=426,families=72,results=results,primary_names=names[:3],possible_signal_primary_names=flags,
        controls=dict(names=read(CACHE/'feature-schema.json')['controls'],mean_nonrobust=controls[labels==0].mean(0).tolist(),
            mean_robust=controls[labels==1].mean(0).tolist(),conditional_adjustment=False),
        resource=resource,total_CPU_seconds=resource['seconds']+packet['resources']['preparation']['seconds'],
        private_family_features_SHA256=digest(CACHE/'family-features.npz'),
        predictor_fits=0,GPU_calls=0,LLM_calls=0,next_action='Stop for user decision; no automated feature search, predictor integration, extra tests or retries.',
        limitations=packet['limitations'])
    save(CACHE/'statistical-results.json',output)
    # Public aggregate is explicitly provisional until independent POST and ROOT acceptance.
    save(STUDY/'result.json',output)
    save(CACHE/'neutral-post-review-packet.json',dict(status='neutral_POST_ready',actual_result_sha256=digest(CACHE/'statistical-results.json'),
        result_path=str(CACHE/'statistical-results.json'),actual_code_sha256=code_hashes(),
        PRE_packet_path=str(CACHE/'neutral-pre-review-packet.json'),PRE_packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),
        actual_private_feature_sha256=digest(CACHE/'family-features.npz'),resource=resource))
    return dict(status=output['status'],result_path=str(STUDY/'result.json'),families=72,predictor_fits=0,GPU_calls=0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','packet','run','_prepare','_run'))
    parser.add_argument('--gate',type=str); parser.add_argument('--allowance',type=float,default=WALL_CAP)
    args=parser.parse_args(); low_priority()
    if args.stage=='prepare': result=supervise('prepare')
    elif args.stage=='packet': result=make_pre_packet()
    elif args.stage=='run':
        if not args.gate: parser.error('--gate is required after neutral fresh PRE/user remarks')
        result=supervise('run',args.gate)
    elif args.stage=='_prepare':
        prepare(args.allowance); result=make_pre_packet()
    else:
        if not args.gate: parser.error('--gate is required')
        result=run(args.gate,args.allowance)
    print(result,flush=True)

if __name__=='__main__': main()
