"""One fixed already-examined inner split; timing resource gate precedes quality.

No outer evaluation, tuning/refit, corpus enlargement, or automatic extension.
Candidate order and checkpoint rule are fixed before observing new validation.
"""
import argparse,time
import numpy as np
from research.phase_sparse__support import (
    CACHE,STUDY,ANCESTOR_CACHE,science_end,PILOT_SECONDS,read,save,
    snapshot,rows_for,require_worker,supervised,record_stop,worker_owned,diagnostic_plan_active,stage_dir,attempt_id,
    continuation_active,RESOURCE_CACHE,ACCEPTED_PLAN,ACCEPTED_ROOT,digest,file_snapshot)
from research.feature_fragments_experiment import inner_splits
from research.phase_sparse_features import views,index_views
from research.phase_sparse_predictor import fit,predict,scores,paired_ci

PILOT_NAMES=('phase_individual_p64','sparse_k1_p32','sparse_k4_p128')
FIXED=dict(grid='small16',hidden=16,lr=.001,wd=.1)

def endpoints():
    result=[]
    def add(name,source,projection=32,**kw):result.append(dict(name=name,source=source,projection=projection,**FIXED,**kw))
    add('phase_all_p32','phase',partitions=[[0,1,2]])
    add('phase_individual_p32','phase',partitions=[[0],[1],[2]])
    for a,b in ((0,1),(0,2),(1,2)):
        add(f'phase_pair{a}{b}_remainder_p32','phase',partitions=[[a,b],[next(i for i in range(3) if i not in (a,b))]])
    add('phase_individual_p64','phase',64,partitions=[[0],[1],[2]])
    add('sparse_all_p32','sparse',mode='whole',k=None)
    for k in (1,2,4,8):add(f'sparse_k{k}_p32','sparse',mode='interleaved',k=k)
    for p in (64,128):add(f'sparse_k4_p{p}','sparse',p,mode='interleaved',k=4)
    add('anchors_all_p32','anchors',partitions=[[0,1,2]])
    for a,b in ((0,1),(0,2),(1,2)):
        add(f'anchors_pair{a}{b}_remainder_p32','anchors',partitions=[[a,b],[next(i for i in range(3) if i not in (a,b))]])
    return result

def comparisons():
    return diagnostic_comparisons() if diagnostic_plan_active() else legacy_comparisons()

def legacy_comparisons():
    # Two source pairs precede optional fragmentation/compression variants.
    result=[('phase_all_p32','phase_individual_p32'),('sparse_all_p32','sparse_k1_p32'),
        ('sparse_all_p32','sparse_k2_p32'),('sparse_all_p32','sparse_k4_p32')]
    result += [('phase_all_p32',f'phase_pair{a}{b}_remainder_p32') for a,b in ((0,1),(0,2),(1,2))]
    result += [('phase_individual_p32','phase_individual_p64')]
    result += [('sparse_all_p32','sparse_k8_p32')]
    result += [('sparse_k4_p32',f'sparse_k4_p{p}') for p in (64,128)]
    # No historical baseline reuse is asserted. These controls, if resource
    # admitted after phase/sparse, are new matched fits with their own receipts.
    result += [('anchors_all_p32',f'anchors_pair{a}{b}_remainder_p32') for a,b in ((0,1),(0,2),(1,2))]
    seen=set();rows=[]
    for a,b in result:
        pending=[n for n in (a,b) if n not in seen];seen.update((a,b))
        rows.append(dict(control=a,candidate=b,pending_new_fits=pending))
    return rows

def diagnostic_comparisons():
    pairs=[('phase_all_p32','phase_individual_p32'),('sparse_all_p32','sparse_k1_p32'),
        ('sparse_all_p32','sparse_k2_p32'),('sparse_all_p32','sparse_k4_p32'),
        ('phase_all_p32','phase_pair01_remainder_p32'),('phase_individual_p32','phase_individual_p64')]
    if continuation_active():pairs=pairs[1:]
    seen={'phase_all_p32','phase_individual_p32'} if continuation_active() else set();result=[]
    for i,(a,b) in enumerate(pairs):
        pending=[n for n in (a,b) if n not in seen];seen.update((a,b))
        result.append(dict(control=a,candidate=b,pending_new_fits=pending,
            contrast='compression_only_same_individual_views' if b=='phase_individual_p64' else 'fragmentation_same_projection'))
    return result

def diagnostic_scope():
    value=scope();pairs=diagnostic_comparisons()
    names=list(dict.fromkeys(n for pair in pairs for n in (pair['control'],pair['candidate'])))
    if continuation_active():names=[n for n in names if n not in ('phase_all_p32','phase_individual_p32')]
    value.update(attempt_id=attempt_id() if diagnostic_plan_active() else 'plan01',endpoint_names=names,configs=[config(n) for n in names],comparisons=pairs,
        historical_baseline_reuse=False,current_run_control_reuse='same exact fitted endpoint within this plan only',
        fit_name_prefix='diagnostic-'+(attempt_id() if diagnostic_plan_active() else 'plan01')+'-',compression_contrast='P64 versus P32; same individual phase views',
        exclusions='all other endpoints; outer predictions; raw18 statistics',no_reanchor=True)
    if continuation_active():value.update(historical_baseline_reuse=True,reused_endpoints=['phase_all_p32','phase_individual_p32'],
        current_run_control_reuse='exact accepted original trained-source bound retained predictions; no retrain/inference/rescore',
        useful_signal_pause=False,authority='Direct USER continue and finish agreed comparisons',comparison_count=5,
        new_fit_count=6,budget_anchor='existing first pilot; never reanchor')
    return value

def verify_baseline_reuse(binding):
    """Exact saved input/config/checkpoint/probability lineage; no scientific recomputation."""
    import torch
    tr,va=populations();names=['phase_all_p32','phase_individual_p32']
    if binding.get('endpoints')!=names or binding.get('inference_or_rescoring') is not False:
        raise RuntimeError('Exact two retained baselines only')
    if set(binding['trained_source_hashes'])!={str(p.relative_to(ACCEPTED_ROOT)) for p in (ACCEPTED_ROOT/'research').glob('phase_sparse_*.py')}:
        raise RuntimeError('Original trained-source binding required')
    for entry in binding['accepted_lineage_files']:
        if digest(entry['path'])!=entry['sha256']:raise RuntimeError('Accepted retained lineage mutation')
    for relative,sha in binding['trained_source_hashes'].items():
        if digest(ACCEPTED_ROOT/relative)!=sha:raise RuntimeError('Original baseline source mutation')
    results={}
    for name in names:
        item=binding['records'][name]
        for entry in item['files']:
            if digest(entry['path'])!=entry['sha256']:raise RuntimeError('Retained baseline byte mutation')
        fitreceipt=read(item['fit_path']);saved=read(item['prediction_path']);row=saved['family_result']
        if (fitreceipt['config']!=config(name) or row['config']!=config(name) or fitreceipt['seed']!=1143
            or fitreceipt['status']!='complete' or fitreceipt['max_epochs']!=48 or fitreceipt['patience']!=8
            or fitreceipt['train_case_ids']!=[r['case_id'] for r in tr]
            or fitreceipt['validation_case_ids']!=[r['case_id'] for r in va]
            or saved['case_ids']!=fitreceipt['validation_case_ids'] or saved['outer_fold']!=1 or saved['inner_fold']!=1
            or row['receipt']!=fitreceipt or fitreceipt['history']!=item['epoch_LR_history']):
            raise RuntimeError('Baseline method/population/checkpoint history mismatch')
        checkpoint=torch.load(item['checkpoint_path'],map_location='cpu',weights_only=False)
        if checkpoint['receipt']!=fitreceipt or checkpoint['fitted_families']!=sorted({r['family_id'] for r in tr}):
            raise RuntimeError('Baseline checkpoint/training-family binding mismatch')
        for key in ('mean','std','coordinate_mass','cmean','cstd'):
            array=np.asarray(checkpoint[key])
            if not np.isfinite(array).all() or array.dtype!=np.float64:
                raise RuntimeError('Baseline finite float64 train-only scaler required')
        if set(row['family_ids'])!={r['family_id'] for r in va}:raise RuntimeError('Baseline family units mismatch')
        labels={r['family_id']:int(r['historical_robust']=='True') for r in va}
        if row['labels']!=[labels[f] for f in row['family_ids']]:raise RuntimeError('Baseline frozen-label alignment mismatch')
        results[name]=row
    if results[names[0]]['family_ids']!=results[names[1]]['family_ids'] or results[names[0]]['labels']!=results[names[1]]['labels']:
        raise RuntimeError('Exact reused paired family alignment required')
    return results

def scope():
    return dict(experiment='phase-sparse-fragments-v1',outer_fold=1,inner_fold=1,seed=1143,
        endpoint_names=[e['name'] for e in endpoints()],configs=endpoints(),comparisons=legacy_comparisons(),
        max_epochs=48,patience=8,checkpoint='inner family LL min_delta1e-6',threshold=.5,
        hyperparameter_selection=False,outer_predictions=False,refit=False,
        pilot_names=list(PILOT_NAMES),pilot_epochs=2,pilot_max_fits=3,pilot_hard_seconds=1800,
        new_budget_seconds=61200,final_reserve_seconds=3600,budget_anchor='first reviewed protected pilot only',
        automatic_extension=False,useful_rule='completed matched comparison: candidate_correct-control_correct>=2 and candidate_LL<=control_LL',
        global_negative_allowed=False,resource_policy='fixed resource-admitted comparison prefix; current plus unfinished fits and tail reserved at every fit',
        historical_baseline_reuse=False,small_raw_cohort_prediction=False)
def validate_scope(value):
    if value!=scope():raise RuntimeError('Exact predeclared fixed-inner candidate contract required')

def config(name):return next(e for e in endpoints() if e['name']==name)
def populations():
    d=snapshot();tr,va=inner_splits(d,d['folds'][0])[0]
    return rows_for(d,tr),rows_for(d,va)

def validate_fit_scope(train,validation,c,name,max_epochs,fixed_epochs,lr_plan,seed,pilot,stage):
    if c not in endpoints() or fixed_epochs is not None or lr_plan is not None:raise RuntimeError('No unreviewed config/refit')
    tr,va=populations()
    expected_name=f'{stage}-'+(attempt_id()+'-' if stage=='diagnostic' and diagnostic_plan_active() else '')+c['name']
    if name!=expected_name or train!=tr or seed!=1143:raise RuntimeError('Exact stage/name/fold/seed required')
    if stage=='pilot':
        if not pilot or c['name'] not in PILOT_NAMES or max_epochs!=2 or validation:raise RuntimeError('Only three timing fits, two epochs, no validation')
    elif stage=='diagnostic':
        if pilot or max_epochs!=48 or validation!=va:raise RuntimeError('Exact diagnostic48cap/no hidden budget shortening')
        if diagnostic_plan_active() and c['name'] not in diagnostic_scope()['endpoint_names']:raise RuntimeError('Endpoint outside exact diagnostic plan')
    else:raise RuntimeError('Unapproved scientific stage')

class ResourceStop(RuntimeError):pass
def admission_forecast(names,resource=None):
    if len(names)!=len(set(names)):raise RuntimeError('Duplicate fit forecast')
    old=read(ANCESTOR_CACHE/'recovery/attempt02/pilot-receipt.json')
    if old['quality_discarded'] is not True:raise RuntimeError('Timing-only resource inputs required')
    oldrecords={r['name']:r for r in old['records']}
    newrecords={r['name']:r for r in resource.get('records',[])} if resource else {}
    tr,va=populations();details=[]
    for name in names:
        c=config(name);source=c['source'];reference=source+'_all';r=oldrecords[reference]
        exact=name in newrecords
        if exact:r=newrecords[name]
        if r['epochs']!=2 or r['status']!='complete' or r['train_cases']!=len(tr):raise RuntimeError('Timing population/epoch mismatch')
        split=1 if exact or '_all_' in name else 2
        compression=1 if exact else max(1,c['projection']/32)
        factor=1.5*split*compression
        rate=r['seconds']/2/len(tr)
        train=rate*len(tr)*48*factor;validation=rate*len(va)*49*factor
        profile=read(RESOURCE_CACHE/'CPU-profile.json')
        numeric=profile['endpoint_forecasts'][name]['additive_CPU_seconds']
        details.append(dict(endpoint=name,reference=name if exact else reference,
            timing_exact_current_config=exact,old_profile_predates_float64_fix=not exact,
            safety_multiplier=1.5,unmeasured_fragmentation_multiplier=split,projection_ratio_multiplier=compression,
            train_cases=len(tr),validation_cases=len(va),epochs=48,validation_passes=49,
            training_seconds=train,unmeasured_validation_forecast_seconds=validation,
            additive_measured_subset_CPU_forecast_seconds=numeric,projected_seconds=train+validation+numeric))
    # Includes byte entry/exit, process/setup, checkpoint serialization,
    # conditional bootstrap/report and small-metadata tail. Heuristic, no bound.
    tail=old['stage_verification_startup_overhead_seconds']*1.5+600
    return dict(projected_seconds=sum(r['projected_seconds'] for r in details)+tail,
        endpoint_details=details,stage_and_completion_tail_seconds=tail,forecast_is_proved_bound=False,
        validation_measured=False,final_reserve_excluded_from_available_science=True)

def diagnostic_forecast(names,resource):
    if continuation_active():
        frozen=read(stage_dir('diagnostic')/'resource-forecast.json')
        if len(names)!=len(set(names)) or any(n not in frozen['endpoint_seconds'] for n in names):
            raise RuntimeError('Only frozen pending continuation endpoints')
        return dict(projected_seconds=sum(frozen['endpoint_seconds'][n] for n in names)+frozen['completion_tail_seconds'],
            endpoint_seconds={n:frozen['endpoint_seconds'][n] for n in names},
            stage_and_completion_tail_seconds=frozen['completion_tail_seconds'],forecast_is_proved_bound=False,
            max_epochs=48,validation_passes=49,final_reserve_excluded_from_available_science=True)
    forecast=admission_forecast(names,resource)
    lifecycle=read(stage_dir('diagnostic')/'resource-lifecycle-evidence.json')
    if lifecycle['extra_unmeasured_lifecycle_seconds']!=300 or lifecycle['wall_is_proved_bound'] is not False:
        raise RuntimeError('Exact lifecycle resource convention required')
    measured_nonfit=max(0,lifecycle['activation_to_final_supervisor_receipt_seconds']-sum(r['seconds'] for r in resource['records']))
    tail=max(forecast['stage_and_completion_tail_seconds'],measured_nonfit*1.5+600)+300
    forecast['projected_seconds']+=tail-forecast['stage_and_completion_tail_seconds']
    forecast.update(stage_and_completion_tail_seconds=tail,measured_pilot_nonfit_seconds=measured_nonfit,
        checkpoint_bootstrap_report_tail_seconds=600,extra_unmeasured_lifecycle_seconds=300,
        measured_wall_is_receipt_timestamp_estimate=True)
    return forecast
def fit_admission(c,train_cases,epochs,guard,name):
    guard.check()
    if guard.protected_stage=='pilot':return
    pending=getattr(guard,'pending_endpoints',None)
    valid=[pair['pending_new_fits'][i:] for pair in comparisons() for i in range(len(pair['pending_new_fits']))]
    if pending not in valid or pending[0]!=c['name']:raise RuntimeError('Exact unfinished comparison required')
    resource=read(RESOURCE_CACHE/'pilot/neutral-resource-packet.json')
    forecast=diagnostic_forecast(pending,resource) if diagnostic_plan_active() else admission_forecast(pending,resource)
    remaining=guard.deadline-time.time();admitted=remaining>=forecast['projected_seconds']
    save(stage_dir('diagnostic')/('fit-admission-'+c['name']+'.json'),dict(admitted=admitted,pending_endpoints=pending,
        forecast=forecast,remaining_scientific_seconds=remaining,checked_unix=time.time()))
    if not admitted:raise ResourceStop('Current plus unfinished comparison and tail exceed new scientific cutoff')

def paired_metrics_ci(y,candidate,control,seed=1042,repeats=5000):
    """Conditional fixed inner-family predictions; no retraining/selection correction."""
    y=np.asarray(y);a=np.asarray(candidate);b=np.asarray(control)
    if y.shape!=a.shape or y.shape!=b.shape or set(y)!={0,1} or not(np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('Paired family arrays')
    def metric(p):
        positive=p[y==1];negative=p[y==0];llp=np.clip(p,1e-7,1-1e-7)
        return np.array([np.mean((p>=.5)==y),.5*(np.mean(positive>=.5)+np.mean(negative<.5)),
            -np.mean(y*np.log(llp)+(1-y)*np.log1p(-llp)),
            np.mean(positive[:,None]>negative)+.5*np.mean(positive[:,None]==negative),np.mean((p-y)**2)])
    delta=metric(a)-metric(b);rng=np.random.default_rng(seed);classes=[np.flatnonzero(y==k) for k in (0,1)];boot=[]
    for _ in range(repeats):
        ix=np.concatenate([rng.choice(c,len(c),replace=True) for c in classes]);old_y=y;y=old_y[ix]
        boot.append(metric(a[ix])-metric(b[ix]));y=old_y
    limits=np.quantile(boot,[.025,.975],axis=0)
    return dict(metrics={name:dict(delta=float(delta[i]),ci95=limits[:,i].tolist())
        for i,name in enumerate(('accuracy','balanced_accuracy','logloss','AUROC','Brier'))},
        unit='family',seed=seed,repeats=repeats,conditional_fixed_inner_predictions=True,
        limitations='same examined inner split; checkpoint/LR/stop and first useful-comparison selection optimism; no split/seed/retraining/multiplicity correction; no outer claim')
def useful(control,candidate):
    n=control['families']
    if candidate['families']!=n:raise RuntimeError('Matched family population required')
    return round(candidate['accuracy']*n)-round(control['accuracy']*n)>=2 and candidate['logloss']<=control['logloss']

def pilot(device):
    started=time.monotonic();guard=require_worker('pilot');tr,_=populations();records=[]
    for name in PILOT_NAMES:
        _,_,receipt=fit(tr,[],config(name),device,guard,'pilot-'+name,max_epochs=2,seed=1143,pilot=True)
        records.append(dict(name=name,status=receipt['status'],epochs=len(receipt['history']),train_cases=len(tr),
            seconds=receipt['seconds'],views_per_epoch=receipt['history'][-1]['views_seen'],
            peak_allocated_bytes=max(r.get('peak_allocated_bytes',0) for r in receipt['history']),
            peak_reserved_bytes=max(r.get('peak_reserved_bytes',0) for r in receipt['history']),
            minimum_cuda_free_bytes=receipt['minimum_observed_cuda_free_bytes']))
    guard.verify_bytes()
    packet=dict(status='TIMING_ONLY_COMPLETE_STOP',records=records,quality_read_or_routed=False,
        optimization_BCE_retained_but_not_read=True,validation_predictions=False,checkpoints_saved=False,
        actual_stage_seconds=time.monotonic()-started,ancestor_budget_reanchored=False,scientific_cutoff_unix=science_end(),
        remaining_scientific_seconds=science_end()-time.time(),scientific_post_review_accepted=False,fresh_POST_required=True)
    packet['full_schedule_forecast']=admission_forecast([e['name'] for e in endpoints()],packet)
    save(CACHE/'pilot/neutral-resource-packet.json',packet);record_stop('Timing complete; resource gate and ROOT decision before diagnostic');return packet

def diagnostic(device):
    guard=require_worker('diagnostic');tr,va=populations();results={};paired=[];reason='predeclared schedule complete'
    directory=stage_dir('diagnostic');prefix='diagnostic-'+attempt_id()+'-' if diagnostic_plan_active() else 'diagnostic-'
    if continuation_active():results=verify_baseline_reuse(read(directory/'baseline-reuse.json'))
    try:
        for pair in comparisons()[:guard.approved_comparison_count]:
            pending=[n for n in (pair['control'],pair['candidate']) if n not in results]
            for i,name in enumerate(pending):
                guard.pending_endpoints=pending[i:]
                model,scale,receipt=fit(tr,va,config(name),device,guard,prefix+name,seed=1143)
                probabilities=predict(model,scale,va,config(name),device,guard)
                metrics,ids,y,p=scores(va,probabilities)
                row=dict(endpoint=name,config=config(name),metrics=metrics,family_ids=ids,labels=y.tolist(),
                    probabilities=p.tolist(),receipt=receipt,scientific_post_review_accepted=False,fresh_POST_required=True)
                save(directory/('predictions-'+name+'.json'),dict(case_ids=[r['case_id'] for r in va],
                    case_probabilities=probabilities.tolist(),family_result=row,outer_fold=1,inner_fold=1))
                results[name]=row
            a,b=results[pair['control']],results[pair['candidate']]
            if a['family_ids']!=b['family_ids'] or a['labels']!=b['labels']:raise RuntimeError('Paired units mismatch')
            signal=useful(a['metrics'],b['metrics']);paired.append(dict(comparison=pair,useful_signal=signal,
                paired_metrics_ci=paired_metrics_ci(a['labels'],b['probabilities'],a['probabilities'])))
            save(directory/'progress.json',dict(results=list(results.values()),comparisons=paired,
                scientific_post_review_accepted=False,fresh_POST_required=True,global_negative_allowed=False))
            if signal and not continuation_active():
                reason=('compression-only useful USER checkpoint; no causal claim' if pair.get('contrast')=='compression_only_same_individual_views'
                    else 'prospective useful USER checkpoint; no automatic expansion');break
    except ResourceStop:reason='resource STOP; incomplete comparisons are not interpreted'
    guard.verify_bytes()
    packet=dict(status='DIAGNOSTIC_CHECKPOINT_STOP',reason=reason,results=list(results.values()),comparisons=paired,
        global_negative_allowed=False,scientific_post_review_accepted=False,fresh_POST_required=True,
        no_outer_predictions=True,remaining_scientific_seconds=science_end()-time.time())
    save(directory/'receipt.json',packet);record_stop(reason);return packet

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['supervise','_worker'])
    parser.add_argument('--stage',choices=['pilot','diagnostic'],required=True);parser.add_argument('--device',choices=['cuda'],default='cuda')
    args=parser.parse_args()
    try:
        if args.command=='supervise':supervised(args.stage,args.device)
        elif args.stage=='pilot':pilot(args.device)
        else:diagnostic(args.device)
    except BaseException as e:
        if args.command=='_worker' and worker_owned(args.stage):
            directory=stage_dir(args.stage) if diagnostic_plan_active() else CACHE/args.stage
            save(directory/'failure.json',dict(error_type=type(e).__name__,error=str(e),scientific_post_review_accepted=False,fresh_POST_required=True));record_stop(str(e))
        raise
if __name__=='__main__':main()
