"""CPU prepare -> fresh PRE -> timing-only pilot -> resource gate -> inner checkpoint.

No command chains stages automatically. Expansion and full nested evaluation
require the user's checkpoint decision; no outer prediction is exposed earlier.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
import re
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from research.feature_fragments__support import (CACHE,STUDY,CODE,FREEZE_SHA,FREEZE,JOB_SOURCE,
    budget,code_hashes,digest,read,save,snapshot,rows_for,stamp,require_worker,supervised,record_stop,
    active_attempt,attempt_suffix,attempt_file,RECOVERY_ATTEMPT,DIAGNOSTIC_ATTEMPT,diagnostic_scope)
from research.feature_fragments_features import audit,audit_additional_semantics,views,view_indices,grouped_indices
from research.feature_fragments_predictor import MAX_EPOCHS,PATIENCE,fit,predict,scores,paired_ci

GRID=(dict(grid='small8',hidden=8,lr=.0003,wd=.01),dict(grid='small16',hidden=16,lr=.001,wd=.1))

def endpoints():
    items=[]
    def add(name,source,projection,**kw): items.append(dict(name=name,source=source,projection=projection,**kw))
    add('output_whole','output',0,mode='whole',k=None)
    for source,projection in [('output',0),('geometry',32)]:
        add(source+'_contiguous128',source,projection,mode='contiguous',k=128)
        for k in (64,128): add(source+'_interleaved'+str(k),source,projection,mode='interleaved',k=k)
    add('sparse_all','sparse',32,mode='whole',k=None)
    for g in (2,3,4,8):
        for mode in ('contiguous','interleaved'): add(f'sparse_{mode}{g}','sparse',32,mode=mode,groups=g)
    for source in ('anchors','phase'):
        add(source+'_all',source,32,partitions=[[0,1,2]])
        add(source+'_individual_views',source,32,partitions=[[0],[1],[2]])
        for a,b in ((0,1),(0,2),(1,2)):
            add(f'{source}_pair{a}{b}_remainder',source,32,partitions=[[a,b],[next(i for i in range(3) if i not in (a,b))]])
    add('phase_q_historical','phase_q_historical',32,partitions=[[0]])
    return items

def configs(endpoint): return [dict(endpoint,**g) for g in GRID]
def inner_splits(d,outer):
    ids=sorted(outer['train']+outer['validation']);y=[d['family_labels'][f] for f in ids]
    return [([ids[int(i)] for i in a],[ids[int(i)] for i in b])
        for a,b in StratifiedKFold(3,shuffle=True,random_state=1042).split(ids,y)]

PILOT_NAMES=('output_interleaved128','geometry_interleaved128','sparse_all','anchors_all','phase_all','phase_q_historical','output_whole')
DIAGNOSTIC_GROUPS=(('output_whole','output_interleaved128'),
    ('anchors_all','anchors_individual_views'),('phase_all','phase_individual_views'),
    ('sparse_all','sparse_interleaved4'),('geometry_contiguous128','geometry_interleaved128'))
DIAGNOSTIC_NAMES=tuple(n for group in DIAGNOSTIC_GROUPS for n in group)+('output_contiguous128',)
# CPU-only screen05 benchmark: additive2×entire new normalization cost for
# 249train/129validation cases,48epochs/49evaluations. Heuristic, not a bound.
CPU_SCALER_FORECAST_SECONDS={'output':4.,'geometry':1731.,'sparse':995.,'anchors':283.,'phase':499.}

def validate_diagnostic_scope(scope):
    if (scope.get('endpoint_names')!=list(DIAGNOSTIC_NAMES) or scope.get('groups')!=[list(g) for g in DIAGNOSTIC_GROUPS]
        or scope.get('grid')!='small16' or scope.get('outer_fold')!=1 or scope.get('inner_fold')!=1
        or scope.get('max_epochs')!=48 or scope.get('patience')!=8 or scope.get('seed')!=1143
        or scope.get('hyperparameter_selection') is not False or scope.get('outer_predictions') is not False
        or scope.get('refit') is not False or scope.get('resource_policy')!='best_effort_control_first_pair_prefix'
        or scope.get('optional_phase_q_historical') is not False
        or scope.get('optional_output_contiguous128_after_allfive') is not True
        or scope.get('useful_signal_rule')!='completed_pair: fragment_correct_families-control_correct_families>=2 and fragment_LL<=control_LL'):
        raise RuntimeError('Exact fixed single-inner diagnostic contract required')

def useful_diagnostic_pair(results,group):
    matched={r['endpoint']:r for r in results if r['endpoint'] in group}
    if set(matched)!=set(group): return False
    control,fragment=(matched[n]['metrics'] for n in group)
    if control['families']!=fragment['families']: raise RuntimeError('Usefulsignal family units differ')
    gain=round(fragment['accuracy']*fragment['families'])-round(control['accuracy']*control['families'])
    return gain>=2 and fragment['logloss']<=control['logloss']

def diagnostic_forecast(names,pilot,d):
    """One fixed config, one own inner train/validation split, no quality inputs.

    Pilot timed training only. Explicit validation charge uses the same measured
    training-case cost for48 epoch evaluations plus one final prediction; this
    is an unmeasured conservative forecast, not a proved bound or validation timing claim.
    """
    if pilot.get('status')!='timing_only_complete' or pilot.get('quality_discarded') is not True:
        raise RuntimeError('Actual timing-only pilot required')
    if len(names)!=len(set(names)) or not set(names)<=set(DIAGNOSTIC_NAMES): raise RuntimeError('Diagnostic endpoint scope')
    tr,va=inner_splits(d,d['folds'][0])[0];nt=len(rows_for(d,tr));nv=len(rows_for(d,va));details=[]
    byname={r['name']:r for r in pilot['records']}
    for name in names:
        e=next(e for e in endpoints() if e['name']==name);source=e['source']
        reference=('output_whole' if name=='output_whole' else source+'_interleaved128' if source in ('output','geometry') else source+'_all')
        r=byname[reference]
        if r.get('status')!='complete' or r.get('epochs')!=2 or not np.isfinite(r['seconds']) or r['seconds']<=0 or r['train_cases']<=0:
            raise RuntimeError('Invalid measured pilot resource record')
        uncertainty=2 if name!=reference else 1
        measured_per_case_epoch=r['seconds']/2/r['train_cases']
        training=measured_per_case_epoch*nt*48*1.5*uncertainty
        validation=measured_per_case_epoch*nv*49*1.5*uncertainty
        numeric=CPU_SCALER_FORECAST_SECONDS[source]
        details.append(dict(endpoint=name,reference=reference,train_cases=nt,validation_cases=nv,
            max_epochs=48,validation_passes=49,safety_multiplier=1.5,split_uncertainty_multiplier=uncertainty,
            training_only_seconds=training,unmeasured_validation_forecast_seconds=validation,
            additive_float64_CPU_normalization_forecast_seconds=numeric,projected_seconds=training+validation+numeric))
    overhead=pilot['stage_verification_startup_overhead_seconds']*1.5+600
    return dict(projected_seconds=sum(r['projected_seconds'] for r in details)+overhead,
        training_only_seconds=sum(r['training_only_seconds'] for r in details)+overhead,
        stage_overhead_seconds=overhead,details=details,max_epochs=48,no_quality_routing=True,
        validation_overhead_measured=False,policy='validation inference+IO charged at trainingcase cost,48 epoch passes plus final prediction')

def diagnostic_prefix(pilot,d,remaining):
    admitted=[];groups=[]
    for group in DIAGNOSTIC_GROUPS:
        candidate=admitted+list(group);forecast=diagnostic_forecast(candidate,pilot,d)
        if forecast['projected_seconds']>remaining: break
        admitted=candidate;groups.append(list(group))
    return dict(endpoint_names=admitted,complete_groups=groups,allfive_forecast_admitted=len(groups)==5,
        forecast=diagnostic_forecast(admitted,pilot,d),remaining_scientific_seconds=remaining)

def validate_fit_scope(train,validation,config,name,max_epochs,fixed_epochs,lr_plan,seed,pilot,stage):
    if config not in [c for e in endpoints() for c in configs(e)]: raise RuntimeError('Unreviewed config')
    d=snapshot();expected=None
    if stage=='pilot' and pilot and name=='pilot-'+config['name']+attempt_suffix() and config['name'] in PILOT_NAMES:
        tr,_=inner_splits(d,d['folds'][0])[0]
        expected=(rows_for(d,tr),[],42)
        if config['grid']!='small16' or max_epochs!=2 or fixed_epochs is not None: raise RuntimeError('Pilot scope')
    elif stage=='diagnostic' and not pilot:
        validate_diagnostic_scope(diagnostic_scope())
        tr,va=inner_splits(d,d['folds'][0])[0]
        if (config['name'] not in DIAGNOSTIC_NAMES or config['grid']!='small16' or max_epochs!=48
            or fixed_epochs is not None or lr_plan is not None or name!=f'diagnostic-{DIAGNOSTIC_ATTEMPT}-{config["name"]}-small16-inner1'):
            raise RuntimeError('Fixed single-inner fit scope; no tuning/refit/epoch cut')
        expected=(rows_for(d,tr),rows_for(d,va),1143)
    elif stage in ('screen','study') and not pilot:
        if config['name'] not in read(CACHE/f'{stage}-resource-gate.json')['endpoint_names']: raise RuntimeError('Endpoint outside resource-admitted scope')
        for outer in ([d['folds'][0]] if stage=='screen' else d['folds']):
            prefix='screen-outer1' if stage=='screen' else 'outer'+str(outer['fold'])
            for k,(tr,va) in enumerate(inner_splits(d,outer),1):
                if name==f'{prefix}-{config["name"]}-{config["grid"]}-inner{k}':
                    if fixed_epochs is not None or max_epochs!=48: raise RuntimeError('Inner maxepoch scope')
                    expected=(rows_for(d,tr),rows_for(d,va),1042+k+outer['fold']*100)
            if stage=='study' and name==f'{prefix}-{config["name"]}-refit':
                winner=read(CACHE/'selections'/f'{prefix}-{config["name"]}.json')['winner']
                if winner['config']!=config or winner['epochs']!=fixed_epochs or winner['lr_plan']!=lr_plan: raise RuntimeError('Own-inner frozen refit scope')
                expected=(rows_for(d,outer['train']+outer['validation']),[],4200+outer['fold'])
    if expected is None or train!=expected[0] or validation!=expected[1] or seed!=expected[2]: raise RuntimeError('Unreviewed fit name/fold/population/seed')

class DiagnosticAdmissionStop(RuntimeError):
    """Resource-only checkpoint with any completed endpoint preserved."""

def fit_admission(config,train_cases,epochs,guard,name):
    guard.check()
    if guard.protected_stage=='pilot': return
    if guard.protected_stage=='diagnostic':
        d=snapshot();pilot=read(CACHE/'recovery/attempt02/pilot-receipt.json')
        pending=getattr(guard,'diagnostic_pending_endpoints',None)
        allowed=[list(g[i:]) for g in DIAGNOSTIC_GROUPS for i in range(len(g))]+[['output_contiguous128']]
        if pending not in allowed or pending[0]!=config['name']: raise RuntimeError('Exact unfinished diagnostic pair required')
        forecast=diagnostic_forecast(pending,pilot,d)
        admitted=guard.deadline-time.time()>=forecast['projected_seconds']
        save(attempt_file('fit-admission-'+config['name']+'.json'),dict(admitted=admitted,pending_endpoints=list(pending),forecast=forecast,remaining_scientific_seconds=guard.deadline-time.time(),checked_unix=time.time()))
        if not admitted: raise DiagnosticAdmissionStop('Unfinished diagnostic pair exceeds immutable resource deadline')
        return
    gate=read(CACHE/f'{guard.protected_stage}-resource-gate.json')
    if gate.get('pilot_sha256')!=digest(CACHE/'pilot-receipt.json'): raise RuntimeError('Actual pilot receipt mutated')
    guard.check([CACHE/'pilot-receipt.json',CACHE/f'{guard.protected_stage}-resource-gate.json'])
    pilot=read(CACHE/'pilot-receipt.json');source=config['source'];endpoint=config['name']
    reference=('output_whole' if endpoint=='output_whole' else 'output_interleaved128' if source=='output'
        else 'geometry_interleaved128' if source=='geometry' else source+'_all' if source!='phase_q_historical' else source)
    record=next(r for r in pilot['records'] if r['name']==reference)
    if record['status']!='complete': raise RuntimeError('Endpoint lacks actual resource pilot')
    projected=record['seconds']/2*train_cases/record['train_cases']*epochs*1.5*(2 if endpoint!=reference else 1)
    remaining=guard.deadline-time.time();admitted=remaining>=projected
    save(CACHE/'fit-admission'/f'{name}.json',dict(admitted=admitted,projected_seconds=projected,
        remaining_scientific_seconds=remaining,checked_unix=time.time(),reference=reference,epochs=epochs))
    if not admitted: raise RuntimeError('Currentfit resource forecast exceeds immutable deadline')

def counts(d,matrix):
    audited={r['case_id']:r for r in read(CACHE/'preparation-receipt.json')['source_checks']}
    result=[]
    for e in matrix:
        total=0;units=0;maximum=0
        for r in d['rows']:
            a=audited[r['case_id']]
            if e['source'] in ('output','geometry'):
                n=int(r['generated_tokens']);ix=view_indices(n,e['k'],e['mode'])
            elif e['source']=='sparse':
                n=a['sparse_frames'];ix=grouped_indices(n,e['groups'],e['mode']) if e.get('groups') else [np.arange(n)]
            elif e['source']=='anchors':
                available=np.flatnonzero(a['anchor_present']);n=len(available)
                ix=[np.arange(sum(i in available for i in group)) for group in e['partitions']]
                ix=[g for g in ix if len(g)]
            else:
                active=[0] if e['source']=='phase_q_historical' else np.flatnonzero(a['phase_mean_valid'])
                n=len(active)*36;ix=[np.arange(36*sum(i in active for i in group)) for group in e['partitions']]
                ix=[g for g in ix if len(g)]
            total+=len(ix);units+=n;maximum=max(maximum,max(map(len,ix)))
        result.append(dict(endpoint=e['name'],cases=len(d['rows']),independent_families=len({r['family_id'] for r in d['rows']}),
            views_per_epoch=total,source_positions_per_epoch=units,max_view_length=maximum,
            complete_position_coverage=True,overlap=False,view_units=('generated token' if e['source'] in ('output','geometry')
                else 'saved selected token frame' if e['source'] in ('sparse','anchors') else 'saved phase block summary')))
    return result

def prepare():
    if (CACHE/'budget.json').exists(): raise RuntimeError('Cannot re-prepare anchored series')
    d=snapshot();r=read(CACHE/'preparation-receipt.json') if (CACHE/'preparation-receipt.json').exists() else audit()
    if not r.get('incremental_semantics_verified'): r=audit_additional_semantics(r)
    if r['phase_presence_cases']!={'Q':426,'R':426,'A':426}: raise RuntimeError('Actual phase population changed; method decision needed')
    matrix=endpoints();exact=counts(d,matrix)
    for entry in r['files']:
        if stamp(entry['path'])!=entry['stamp']: raise RuntimeError('Input changed since CPU source audit')
    save(CACHE/'scope-config-matrix.json',dict(endpoints=matrix,grid=list(GRID),counts=exact,max_epochs=MAX_EPOCHS,
        early_stopping=dict(metric='inner family LL',min_delta=1e-6,patience=PATIENCE),
        grid_selection='maximum pooled own3innerfamilyACC, then minimum LL, then stable grid name',
        screening_max_fits=len(matrix)*2*3,full_nested_max_fits=len(matrix)*10*7,
        source_population='same426cases72families; phase0Q separate matched historical sample unit'))
    widths=dict(output=3,geometry=468,sparse=49152,anchors=147456,phase=8192,phase_q_historical=8192)
    parameters=[]
    for e in matrix:
        for c in configs(e):
            width=widths[e['source']];p=c['projection'];h=c['hidden'];input_width=p or width
            projection=(width*p+p) if p else 0
            gru=3*h*input_width+3*h*h+6*h
            head=(h+8)*16+16+16+1 if e['source']=='phase_q_historical' else h+8+1
            parameters.append(dict(endpoint=e['name'],grid=c['grid'],width=width,parameters=projection+gru+head,
                estimated_parameter_gradient_AdamW_bytes=(projection+gru+head)*16))
    save(CACHE/'CPU-resource-proposal.json',dict(status='UNANCHORED_actual_GPU_timing_required',
        budget_seconds=43200,final_reserve_seconds=3600,pilot_max_seconds=3600,max_epochs=48,patience=8,
        max_screen_fits=len(matrix)*6,max_screen_epochs=len(matrix)*6*48,
        max_nested_fits=len(matrix)*70,max_nested_epochs=len(matrix)*70*48,
        unique_immutable_file_bytes=sum(e['stamp']['size'] for e in r['files']),
        verification='each protected stage start and end; full byte verification counted inside budget',
        parameters=parameters,exact_view_counts=exact,pilot_priority=list(PILOT_NAMES),
        mandatory_representation_coverage=['output','geometry','sparse','anchors','phase'],
        timing_forecast_available=False,no_GPU_cost_claim_from_CPU=True,
        admission='actual pilot seconds/case + measured stage startup/verification overhead×1.5+600sec; current fullstage/currentfit forecast',
        no_promise_entire_matrix_fits=True))
    files=list(r['files'])
    for path in CODE+[STUDY/'PLAN_RU.md',CACHE/'scope-config-matrix.json',JOB_SOURCE]:
        files.append(dict(path=str(path.resolve()),sha256=digest(path),stamp=stamp(path)))
    save(CACHE/'stage-manifest.json',dict(files=files,byte_verification='each protected stage entry and before acceptance',
        per_batch='stat current case input and STOP/deadline; no multi-GB hashing per batch',
        limitation='A malicious same-size mutation restoring exact timestamps may only be caught at final byte verification'))
    cpu=read(CACHE/'CPU-checks.json')
    if cpu['failures'] or cpu['errors'] or cpu['source_code_hashes']!=code_hashes(): raise RuntimeError('Current CPU checks required')
    packet=dict(experiment_id='feature-fragments-gru-v1',status='neutral_PRE_ready_zero_scientific_fits',
        objective='Compare complete disjoint many-view GRU training across five saved representation groups',
        code_hashes=code_hashes(),plan_sha256=digest(STUDY/'PLAN_RU.md'),input_freeze_sha256=FREEZE_SHA,
        preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json'),cpu_checks_sha256=digest(CACHE/'CPU-checks.json'),
        scope_matrix_sha256=digest(CACHE/'scope-config-matrix.json'),stage_manifest_sha256=digest(CACHE/'stage-manifest.json'),
        CPU_resource_proposal_sha256=digest(CACHE/'CPU-resource-proposal.json'),test_source_sha256=cpu['test_source_sha256'],
        job_source_sha256=digest(JOB_SOURCE),data=dict(cases=426,families=72,outer_folds=10,inner_folds=3,
            phase_presence=r['phase_presence_cases'],phase_absent=['G_unsegmented'],full_answer_h=False),
        view_rule='N positions, M=ceil(N/K); all j0..M-1: j+t*M<N; contiguous all chunks. All positions exactly once per epoch',
        loss='per-view inherited-label BCE; equal family/case mass; view mass len(view)/N; no pooled-probability BCE',
        aggregation='position-weighted view probabilities -> case; equal mean cases -> family; threshold .5',
        model='shared trainable projection32 for geometry468/sparse49152/anchors147456/phase8192; output3 native; GRU8/16',
        phase='mean + sample variance M2/(n-1); signedlog;36block rows per available phase; masks n==0,n<=1; absentG excluded',
        selection='own3inner pooled familyACC, LL deterministic tie; innerfamilyLL checkpoint/earlystop; no outer selection',
        max_epochs=48,patience=8,grid=list(GRID),endpoints=matrix,
        pilot=dict(names=list(PILOT_NAMES),epochs=2,quality_metrics=False,maximum_wall_seconds=3600,
            outer_fold=1,inner_fold=1,learned_weights_predictions_discarded=True,
            order='allfive sources plus matchedphaseQ first; whole output last optional resource admission'),
        checkpoint=dict(stage='screen',outer_fold=1,inner_folds=3,outer_predictions=False,
            allfive_sources_before_global_negative=True,mandatory_stop_after_screen=True,
            useful_signal_rule='preliminary pooled inner ACC>=.60 and LL<log(2); exploratory signal only',
            remaining_endpoint_admission='actual pilot resource timing only; explicit root endpoint list; no quality routing'),
        budget=dict(seconds=43200,final_reserve_seconds=3600,user_authorized=True,status='UNANCHORED',
            anchor='before first protected pilot child startup/input verification',old_budget_reused=False,extension=False),
        executed=dict(scientific_fits=0,scientific_evaluation=0,GPU=0,LLM_inference=0),
        expansion=dict(automatic=False,requires='useful inner signal, user checkpoint decision, fresh exact PRE',
            choices=['K16/32','output+geometry','compressionnone468/learned16/32/64/sharedblock13/PCAtrainonly',
                'bestresponse+frozenphase0h inner-trained checkpoint branch/scaler','savedhcombinations']),
        limitations=['Previously explored cohort: exploratory not pristine test','Independent units72families regardless of views',
            'Fixed OOF paired bootstrap omits retraining/CV/multiplicity uncertainty',
            'No promise that all endpoints or all10outerfits fit12h; resource-only admission must precede work'])
    save(CACHE/'neutral-pre-review-packet.json',packet)
    for name in ('root-run-gate.json','screen-resource-gate.json','study-resource-gate.json'):
        if not (CACHE/name).exists(): save(CACHE/name,dict(approved=False,reason='awaiting exact fresh PRE/remarks/resource admission',allowed_stages=[]))
    save(STUDY/'result.json',dict(status='prepared_awaiting_fresh_PRE',scientific_fits=0,GPU=0,budget='UNANCHORED',
        input_freeze_sha256=FREEZE_SHA,cases=426,families=72,private_packet_sha256=digest(CACHE/'neutral-pre-review-packet.json')))
    receipt=dict(status='neutral_PRE_ready',path=str(CACHE/'neutral-pre-review-packet.json'),packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),
        code_hashes=code_hashes(),CPU_checks=cpu['tests_run'],scientific_fits=0,GPU=0,budget_anchor_exists=False,
        all_gates_false=True,screen_endpoints=len(matrix),screen_max_fits=len(matrix)*6,full_nested_max_fits=len(matrix)*70)
    save(CACHE/'ready-receipt.json',receipt);return receipt

def resource_forecast(names,pilot,d,stage):
    if pilot['status']!='timing_only_complete' or not pilot['quality_discarded']: raise RuntimeError('Actual resource pilot required')
    byname={r['name']:r for r in pilot['records']};pilot_train,_=inner_splits(d,d['folds'][0])[0]
    for record in pilot['records']:
        if record.get('status')=='resource_inadmissible' and record['name']=='output_whole': continue
        if record.get('epochs')!=2 or not np.isfinite(record.get('seconds',0)) or record.get('seconds',0)<=0:
            raise RuntimeError('Invalid actual pilot duration/epoch count')
    base=len(rows_for(d,pilot_train));seconds=0.;details=[]
    for name in names:
        e=next(x for x in endpoints() if x['name']==name)
        reference=('output_whole' if name=='output_whole' else 'output_interleaved128' if e['source']=='output'
            else 'geometry_interleaved128' if e['source']=='geometry' else e['source']+'_all' if e['source']!='phase_q_historical' else 'phase_q_historical')
        record=byname[reference]
        ratios=[]
        for outer in ([d['folds'][0]] if stage=='screen' else d['folds']):
            ratios.extend(2*len(rows_for(d,tr))/base for tr,_ in inner_splits(d,outer))
            if stage=='study': ratios.append(len(rows_for(d,outer['train']+outer['validation']))/base)
        cost=record['seconds']/2*sum(ratios)*MAX_EPOCHS*1.5
        # Disjoint split heads receive a further2x uncertainty margin vs baseline timing.
        if name!=reference: cost*=2
        seconds+=cost;details.append(dict(endpoint=name,reference=reference,projected_seconds=cost))
    overhead=pilot.get('stage_verification_startup_overhead_seconds',0)*1.5+600
    return dict(projected_seconds=seconds+overhead,details=details,max_epochs=48,
        stage_overhead_seconds=overhead,no_quality_routing=True)

def pilot(device):
    began=time.monotonic();guard=require_worker('pilot');d=snapshot();tr,va=inner_splits(d,d['folds'][0])[0];records=[]
    for name in PILOT_NAMES:
        e=next(x for x in endpoints() if x['name']==name);c=configs(e)[1]
        # Whole sequence is admitted by resource only after all five source pilots.
        try:
            _,_,r=fit(rows_for(d,tr),[],c,device,guard,'pilot-'+name+attempt_suffix(),max_epochs=2,pilot=True)
        except RuntimeError as error:
            if name=='output_whole' and str(error).startswith('Live GPU reserve'):
                records.append(dict(name=name,status='resource_inadmissible',reason=str(error)));continue
            raise
        records.append(dict(name=name,attempt_id=active_attempt(),fit_id='pilot-'+name+attempt_suffix(),status='complete',seconds=r['seconds'],epochs=2,
            minimum_observed_cuda_free_bytes=r['minimum_observed_cuda_free_bytes'],train_cases=len(rows_for(d,tr)),
            maximum_peak_reserved_bytes=max(v.get('peak_reserved_bytes',0) for v in r['history'])))
    guard.verify_bytes()
    receipt=dict(status='timing_only_complete',records=records,quality_discarded=True,
        predictions_saved=False,checkpoints_saved=False,absolute_deadline_unix=budget()['absolute_deadline_unix'],
        actual_stage_seconds=time.monotonic()-began,
        stage_verification_startup_overhead_seconds=max(0,time.monotonic()-began-sum(r.get('seconds',0) for r in records)))
    receipt.update(attempt_id=active_attempt(),previous_failed_fit_attempts=1 if active_attempt()==RECOVERY_ATTEMPT else 0,
        maximum_successful_timing_fits=7,optimization_diagnostic_retention='training BCE is not validation quality; never read or used for routing')
    save(attempt_file('pilot-receipt.json'),receipt)
    valid=[e['name'] for e in endpoints() if e['name']!='output_whole' or next(x for x in records if x['name']=='output_whole')['status']=='complete']
    save(attempt_file('resource-proposal.json'),dict(status='STOP_for_root_resource_admission',
        full_screen=resource_forecast(valid,receipt,d,'screen'),full_nested=resource_forecast(valid,receipt,d,'study'),
        scientific_seconds_remaining=budget()['absolute_deadline_unix']-time.time()-3600,
        budget_unchanged=True,allfive_sources_timed=True,no_automatic_next_stage=True))
    return receipt

def stage_endpoints(stage,d):
    gate=read(CACHE/f'{stage}-resource-gate.json');pilot=read(CACHE/'pilot-receipt.json');names=gate['endpoint_names']
    if not names or len(names)!=len(set(names)) or not set(names)<={e['name'] for e in endpoints()}: raise RuntimeError('Explicit reviewed endpoint list required')
    selected=[e for e in endpoints() if e['name'] in names]
    if not {'output','geometry','sparse','anchors','phase'}<={e['source'] for e in selected}: raise RuntimeError('Allfive groups required before global conclusion')
    forecast=resource_forecast(names,pilot,d,stage);remaining=budget()['absolute_deadline_unix']-time.time()-3600
    if forecast['projected_seconds']>remaining or gate.get('pilot_sha256')!=digest(CACHE/'pilot-receipt.json'):
        raise RuntimeError('Current fullstage resource admission rejected; no partial hidden epoch cuts')
    if stage=='study' and gate.get('user_checkpoint_decision_delivered') is not True: raise RuntimeError('User checkpoint decision required')
    return selected

def own_inner(d,outer,e,device,guard,prefix):
    prior=CACHE/'selections'/f'screen-outer1-{e["name"]}.json'
    if prefix=='outer1' and prior.exists():
        completed=read(CACHE/'screen-receipt.json')
        if completed.get('complete') is not True: raise RuntimeError('Incomplete screen cannot be reused')
        frozen=read(prior)
        if {r['config']['grid'] for r in frozen['results']}!={'small8','small16'}: raise RuntimeError('Screen grid changed')
        frozen.update(reused_from=str(prior),no_repeat_fit=True)
        save(CACHE/'selections'/f'{prefix}-{e["name"]}.json',frozen)
        return frozen['winner']
    results=[]
    for c in configs(e):
        records=[];allrows=[];allprob=[]
        for k,(tr,va) in enumerate(inner_splits(d,outer),1):
            name=f'{prefix}-{e["name"]}-{c["grid"]}-inner{k}'
            train=rows_for(d,tr);validation=rows_for(d,va)
            model,scale,r=fit(train,validation,c,device,guard,name,seed=1042+k+outer['fold']*100)
            p=predict(model,scale,validation,c,device,guard);records.append(r);allrows.extend(validation);allprob.extend(p.tolist())
            save(CACHE/'inner-predictions'/f'{name}.json',[dict(case_id=x['case_id'],family_id=x['family_id'],
                label=int(x['historical_robust']=='True'),outer_fold=outer['fold'],inner_fold=k,probability=float(v)) for x,v in zip(validation,p)])
            del model
        metric,_,_,_=scores(allrows,allprob)
        epochs=max(1,int(np.median([r['best_epoch'] for r in records])))
        lrplan=[float(np.median([r['history'][min(i,len(r['history'])-1)]['lr'] for r in records])) for i in range(epochs)]
        results.append(dict(config=c,metrics=metric,epochs=epochs,lr_plan=lrplan))
    winner=min(results,key=lambda r:(-r['metrics']['accuracy'],r['metrics']['logloss'],r['config']['grid']))
    save(CACHE/'selections'/f'{prefix}-{e["name"]}.json',dict(winner=winner,results=results,
        criterion='own pooled3inner familyACC thenLL then grid name',own_outer_predictions_seen=False))
    return winner

def screen(device):
    guard=require_worker('screen');d=snapshot();selected=stage_endpoints('screen',d);rows=[]
    # Round source families first: no output/geometry-only globalnegative stop.
    selected.sort(key=lambda e:(e['name'] not in PILOT_NAMES,list(('output','geometry','sparse','anchors','phase','phase_q_historical')).index(e['source']),e['name']))
    for e in selected:
        w=own_inner(d,d['folds'][0],e,device,guard,'screen-outer1');rows.append(w)
        save(CACHE/'screen-progress.json',dict(results=rows,complete=False,outer_predictions=0))
    guard.verify_bytes()
    useful=[r['config']['name'] for r in rows if r['metrics']['accuracy']>=.60 and r['metrics']['logloss']<np.log(2)]
    receipt=dict(status='CHECKPOINT_STOP_FOR_USER_DECISION',complete=True,outer_predictions=0,results=rows,
        useful_preliminary_inner_signal=useful,criterion='ACC>=.60 and LL<log2; exploratory only',
        no_automatic_expansion=True,no_automatic_full_study=True)
    save(CACHE/'screen-receipt.json',receipt);save(STUDY/'checkpoint.json',receipt)
    return receipt

def diagnostic(device):
    guard=require_worker('diagnostic');d=snapshot();scope=diagnostic_scope();validate_diagnostic_scope(scope)
    tr,va=inner_splits(d,d['folds'][0])[0];train=rows_for(d,tr);validation=rows_for(d,va)
    pilot=read(CACHE/'recovery/attempt02/pilot-receipt.json');results=[];completed_groups=[];stop_reason='allfive_complete'
    def run_endpoint(endpoint,reference_endpoint):
        e=next(e for e in endpoints() if e['name']==endpoint);c=configs(e)[1]
        name=f'diagnostic-{DIAGNOSTIC_ATTEMPT}-{endpoint}-small16-inner1'
        model,scale,r=fit(train,validation,c,device,guard,name,seed=1143)
        p=predict(model,scale,validation,c,device,guard);metric,ids,y,pfamily=scores(validation,p)
        save(attempt_file('predictions-'+endpoint+'.json'),[dict(case_id=x['case_id'],family_id=x['family_id'],
            label=int(x['historical_robust']=='True'),outer_fold=1,inner_fold=1,probability=float(v)) for x,v in zip(validation,p)])
        record=dict(endpoint=endpoint,config=c,metrics=metric,best_epoch=r['best_epoch'],
            lr_plan=[h['lr'] for h in r['history']],fit_name=name,unit='family',inner_diagnostic_only=True)
        if endpoint!=reference_endpoint:
            reference=read(attempt_file('predictions-'+reference_endpoint+'.json'))
            _,rid,ry,rp=scores([dict(family_id=x['family_id'],historical_robust=str(bool(x['label']))) for x in reference],[x['probability'] for x in reference])
            if ids!=rid or not np.array_equal(y,ry): raise RuntimeError('Paired diagnostic families differ')
            record['paired_vs_'+reference_endpoint]=paired_ci(y,pfamily,rp)
        results.append(record);del model
        save(attempt_file('progress.json'),dict(results=results,completed_groups=completed_groups,outer_predictions=0,complete=False,
            scientific_post_review_accepted=False,fresh_POST_required=True))
    for group in DIAGNOSTIC_GROUPS:
        # Admit a whole matched source group before its first fit. Actual prior
        # elapsed time, never validation quality, determines resource admission.
        forecast=diagnostic_forecast(list(group),pilot,d);remaining=guard.deadline-time.time()
        admission=dict(group=list(group),forecast=forecast,remaining_seconds=remaining,admitted=forecast['projected_seconds']<=remaining)
        save(attempt_file('group-admission-'+group[0]+'.json'),admission)
        if not admission['admitted']: stop_reason='next_matched_group_resource_inadmissible';break
        try:
            for i,endpoint in enumerate(group):
                guard.diagnostic_pending_endpoints=list(group[i:])
                run_endpoint(endpoint,group[0])
        except DiagnosticAdmissionStop:
            stop_reason='unfinished_matched_group_resource_inadmissible';break
        completed_groups.append(list(group))
        # A useful completed comparison pauses for a user decision. It cannot
        # trigger expansion, tuning, outer fits or a globalnegative conclusion.
        if useful_diagnostic_pair(results,group):
            stop_reason='useful_single_inner_signal_user_checkpoint';break
    # Secondary contiguous output is resource-only optional after allfive, and
    # never displaces a primary matched source pair or a usefulsignal checkpoint.
    optional_admitted=False
    if len(completed_groups)==5 and stop_reason=='allfive_complete':
        optional=diagnostic_forecast(['output_contiguous128'],pilot,d)
        optional_admitted=optional['projected_seconds']<=guard.deadline-time.time()
        save(attempt_file('optional-output-contiguous-admission.json'),dict(admitted=optional_admitted,forecast=optional))
        if optional_admitted:
            guard.diagnostic_pending_endpoints=['output_contiguous128']
            try: run_endpoint('output_contiguous128','output_whole')
            except DiagnosticAdmissionStop:
                optional_admitted=False;stop_reason='optional_output_resource_inadmissible'
    guard.verify_bytes()
    useful=any(useful_diagnostic_pair(results,g) for g in DIAGNOSTIC_GROUPS)
    if optional_admitted:
        optional_useful=useful_diagnostic_pair(results,('output_whole','output_contiguous128'))
        useful=useful or optional_useful
        if optional_useful: stop_reason='useful_optional_output_signal_user_checkpoint'
    receipt=dict(status='CHECKPOINT_STOP_FOR_USER_DECISION',results=results,completed_groups=completed_groups,
        stop_reason=stop_reason,allfive_matched_groups_complete=len(completed_groups)==5,global_negative_allowed=False,
        predefined_useful_signal=useful,
        limited_no_predefined_signal_observed=len(completed_groups)==5 and not useful,
        scientific_post_review_accepted=False,fresh_POST_required=True,
        permitted_description='No predefined signal observed in this fixedsingleinner diagnostic' if len(completed_groups)==5 and not useful else 'Preliminary matchedpair observations only; no generalnegative claim',
        optional_output_contiguous128_admitted=optional_admitted,
        exploratory_single_inner=True,hyperparameter_selection=False,outer_predictions=0,refit=False,
        useful_signal_rule=scope['useful_signal_rule'],
        validation_reused_for_early_stopping_and_report=True,no_automatic_expansion=True,no_automatic_full_study=True,
        limitation='22 validationfamilies; early stopping and reporting on sameinner yields optimistic diagnostic, not outer test/OOF evidence')
    save(attempt_file('receipt.json'),receipt)
    return receipt

def study(device):
    guard=require_worker('study');d=snapshot();selected=stage_endpoints('study',d);oof=[]
    for outer in d['folds']:
        winners={e['name']:own_inner(d,outer,e,device,guard,f'outer{outer["fold"]}') for e in selected}
        # Freeze all own-inner choices before any currentfold outer predictions.
        save(CACHE/'outer-choice-freeze'/f'outer{outer["fold"]}.json',winners)
        for e in selected:
            w=winners[e['name']];name=f'outer{outer["fold"]}-{e["name"]}-refit'
            model,scale,_=fit(rows_for(d,outer['train']+outer['validation']),[],w['config'],device,guard,name,
                fixed_epochs=w['epochs'],lr_plan=w['lr_plan'],seed=4200+outer['fold'])
            test=rows_for(d,outer['test']);p=predict(model,scale,test,w['config'],device,guard)
            oof.extend(dict(endpoint=e['name'],case_id=r['case_id'],family_id=r['family_id'],
                label=int(r['historical_robust']=='True'),historical_robust=r['historical_robust'],outer_fold=outer['fold'],
                probability=float(v)) for r,v in zip(test,p));save(CACHE/'oof.json',oof);del model
    guard.verify_bytes();summary=[]
    for e in selected:
        values=[r for r in oof if r['endpoint']==e['name']]
        metric,ids,y,p=scores(values,[r['probability'] for r in values]);summary.append(dict(endpoint=e['name'],metrics=metric))
        reference=next((x for x in selected if x['source']==e['source'] and (x['name'].endswith('_all') or x['name']=='output_contiguous128' or x['name']=='geometry_contiguous128')),None)
        if reference is not None:
            rv=[r for r in oof if r['endpoint']==reference['name']];_,rid,ry,rp=scores(rv,[r['probability'] for r in rv])
            if ids!=rid or not np.array_equal(y,ry): raise ValueError('Paired family alignment')
            summary[-1]['paired_vs_'+reference['name']]=paired_ci(y,p,rp)
    result=dict(status='completed_awaiting_fresh_POST',cases=426,families=72,summary=summary,
        scientific_post_review_accepted=False,private_oof_sha256=digest(CACHE/'oof.json'),source_code_hashes=code_hashes())
    save(STUDY/'result.json',result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','supervise','_worker'])
    parser.add_argument('--stage',choices=['pilot','screen','study','diagnostic'],default='pilot');parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--attempt',choices=['attempt01',RECOVERY_ATTEMPT,DIAGNOSTIC_ATTEMPT],default='attempt01')
    a=parser.parse_args()
    os.environ['FEATURE_FRAGMENTS_ATTEMPT']=a.attempt
    try:
        value=prepare() if a.command=='prepare' else supervised(a.stage,a.device) if a.command=='supervise' else {'pilot':pilot,'screen':screen,'study':study,'diagnostic':diagnostic}[a.stage](a.device)
    except BaseException as error:
        if a.command=='_worker':
            save(attempt_file(f'failure-{a.stage}.json'),dict(status='failed',stage=a.stage,attempt_id=active_attempt(),
                error_type=type(error).__name__,error=str(error),time_unix=time.time(),complete=False))
            record_stop(f'{a.stage}: {type(error).__name__}: {error}')
            result_path=attempt_file('result.json') if active_attempt() in (RECOVERY_ATTEMPT,DIAGNOSTIC_ATTEMPT) else STUDY/'result.json'
            save(result_path,dict(status='stopped_partial',complete=False,stage=a.stage,requires_fresh_POST_before_any_claim=True,
                scientific_post_review_accepted=False,fresh_POST_required=True))
        raise
    print(json.dumps(value,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
