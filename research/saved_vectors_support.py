"""Private files, immutable cohort and separately approved bounded Windows series."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'4')
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('C:/Dev/AIMO-Interpretability-Challenge-2026')
CORPUS=SOURCE/'data/eos-corpus'
PRIOR=Path('C:/Dev/AIMO-phase-summary-study/.runtime/phase-summary-study-v1')
FREEZE=Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
FREEZE_SHA='ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
CACHE=ROOT/'.runtime/saved-vectors-gru-v1'
STUDY=ROOT/'experiments/saved-vectors-gru-v1'
NEW_SERIES_ID='resume-20261005'
NEW_BUDGET_SECONDS=43200
ANCHORED_PACKET_SHA='f2992216ec902c639ae39399470bd8dad24ade8e91fbcd4d12598ebaf1007d2a'
CONSUMED_BUDGET_SHA='8434ba1ce6271f630e02c144ab9f803dd0ac7dbcebb2247ecfe0355ba5da699c'
CORE_PROPOSAL_SHA='737411192f44f4ce1d758aadc576cf7e292d7303b2c1133675d6b17f9b81c03a'
CORE_NAMES=['metadata_alone','metadata_plus_phase','anchors_alone','anchors_plus_phase','sparse_alone','sparse_plus_phase','both_alone','both_plus_phase']
CODE=[ROOT/'research'/('saved_vectors_'+n+'.py') for n in ('features','predictor','experiment','support')]
CODE += [ROOT/'research'/n for n in ('phase_summary_features.py','phase_summary_predictor.py','length_removed_predictor.py','geometry_gru_support.py')]
_verified_inputs=None
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    atomic_replace(tmp,p)
def reserve_file(p,value):
    """Exclusive creation: an interrupted reservation remains consumed."""
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        f.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    return value
def atomic_replace(a,b):
    for delay in (0,.02,.05,.1,.25,.5,1):
        if delay:time.sleep(delay)
        try:return Path(a).replace(b)
        except PermissionError:
            if delay==1:raise
def code_hashes():return {str(p.relative_to(ROOT)):digest(p) for p in CODE}
def snapshot():
    if digest(FREEZE)!=FREEZE_SHA:raise ValueError('Frozen source changed')
    d=read(FREEZE);assert len(d['rows'])==426 and len(d['family_labels'])==72 and len(d['folds'])==10
    assert len({r['case_id'] for r in d['rows']})==426
    assert sorted(f for s in d['folds'] for f in s['test'])==sorted(d['family_labels'])
    for s in d['folds']:assert not set(s['train']+s['validation'])&set(s['test'])
    return d
def require_gate(stage):
    global _verified_inputs
    if stage!='finalize' and ((CACHE/'GPU-paused.json').exists() or (CACHE/'STOP').exists()):raise RuntimeError('Explicit GPU/resource hold/STOP; no scientific launch')
    packet=read(CACHE/'neutral-pre-review-packet.json');gate=read(CACHE/'root-run-gate.json')
    if (gate.get('approved') is not True or stage not in gate.get('allowed_stages',[]) or
        gate.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json') or
        not gate.get('fresh_sol_review') or not gate.get('remarks_delivered_to_user') or
        packet['code_hashes']!=code_hashes() or packet['input_freeze_sha256']!=digest(FREEZE) or
        packet['preparation_receipt_sha256']!=digest(CACHE/'preparation-receipt.json') or
        packet['prior_checkpoint_audit_sha256']!=digest(CACHE/'prior-checkpoint-audit.json') or
        packet['plan_sha256']!=digest(STUDY/'PLAN_RU.md')):raise RuntimeError('Fresh exact PRE and root gate required')
    identity=(gate['packet_sha256'],packet['preparation_receipt_sha256'])
    if _verified_inputs!=identity:
        for name,sha in read(CACHE/'preparation-receipt.json')['array_sha256'].items():
            if digest(CACHE/name)!=sha:raise RuntimeError('Prepared array bytes changed')
        for name,sha in read(CACHE/'prior-checkpoint-audit.json')['prior_arrays_sha256'].items():
            if digest(PRIOR/name)!=sha:raise RuntimeError('Readonly prior feature array bytes changed')
        _verified_inputs=identity
    if stage!='pilot':
        g=read(CACHE/'root-resource-gate.json')
        if (g.get('approved') is not True or g.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json') or
            g.get('pilot_receipt_sha256')!=digest(series_file('pilot-receipt.json')) or
            g.get('forecast_sha256')!=digest(series_file('resource-forecast.json')) or
            g.get('new_series_id')!=NEW_SERIES_ID or g.get('budget_sha256')!=digest(series_file('budget.json')) or
            g.get('absolute_deadline_unix')!=anchor_budget()['absolute_deadline_unix']):raise RuntimeError('Measured exact new-series pilot/resource/deadline gate required')
        if stage not in ('study','finalize'):raise RuntimeError('Fixed core scope excludes adaptive and extra dispatch')
        require_core_scope(packet=packet,finalizing=stage=='finalize')
        if stage=='finalize' and time.time()>=anchor_budget()['absolute_deadline_unix']:raise TimeoutError('Unchanged total finalization deadline exhausted')
    return packet
def require_fit(context,cfg):
    if context['stage'] not in ('pilot','study','outer_refit'):raise RuntimeError('Fixed core forbids adaptive/unrecognized fit stages')
    require_gate('pilot' if context['stage']=='pilot' else 'study')
    if (CACHE/'selection-freeze.json').exists():raise RuntimeError('Selection permanently closed')
    g=read(CACHE/'root-run-gate.json');fits=list((CACHE/'fits').glob('*/receipt.json'))
    if not 0<g['maximum_actual_fits']<=363 or len(fits)>=g['maximum_actual_fits']:raise RuntimeError('Approved fit ceiling exhausted')
    if context['stage']=='pilot' and sum(read(p)['identity']['context']['stage']=='pilot' for p in fits)>=3:raise RuntimeError('Single pilot maximum three actual fits exhausted')
    if context['stage']=='pilot' and cfg not in read(CACHE/'neutral-pre-review-packet.json')['pilot']['configs']:raise RuntimeError('Pilot config outside scope')
    if context['stage']=='pilot':require_pilot_child()
    else:
        require_core_scope(cfg,context);require_study_child();admit_core_work(cfg['name'],context)
def anchor_budget():
    p=CACHE/NEW_SERIES_ID/'budget.json'
    if p.exists():
        b=read(p);authority=budget_authority()
        if (b.get('series_id')!=NEW_SERIES_ID or b.get('budget_seconds')!=NEW_BUDGET_SECONDS or
            b['absolute_deadline_unix']-b['started_unix']!=NEW_BUDGET_SECONDS or
            b.get('authority')!=authority or b.get('automatic_extension') is not False or b.get('automatic_retry') is not False or
            b.get('final_reserve_seconds')!=3600 or b.get('maximum_actual_fits')!=363):raise RuntimeError('New-series immutable budget/authority changed')
        launch=p.with_name('pilot-launch.json')
        if launch.exists() and read(launch)['budget']!=b:raise RuntimeError('New-series budget differs from consumed pilot launch')
        return b
    p=CACHE/'budget.json'
    if p.exists():
        b=read(p)
        if b['budget_seconds']!=28800 or b['absolute_deadline_unix']-b['started_unix']!=28800:raise RuntimeError('Invalid budget anchor')
        if (CACHE/'pilot-launch.json').exists() and read(CACHE/'pilot-launch.json')['budget']!=b:raise RuntimeError('Original pilot budget anchor changed')
        return b
    raise RuntimeError('Original budget missing; no implicit scientific budget creation')
def series_file(name):
    folder=CACHE/NEW_SERIES_ID
    return folder/name if (folder/'budget.json').exists() else CACHE/name
def budget_authority():
    gate=read(CACHE/'root-run-gate.json');proposal=read(CACHE/'new-budget-proposal.json');packet_sha=digest(CACHE/'neutral-pre-review-packet.json')
    if (gate.get('approved') is not True or gate.get('packet_sha256')!=packet_sha or
        gate.get('new_budget_user_approved') is not True or gate.get('new_series_id')!=NEW_SERIES_ID or
        gate.get('approved_new_budget_seconds')!=NEW_BUDGET_SECONDS or
        gate.get('budget_proposal_sha256')!=digest(CACHE/'new-budget-proposal.json') or
        gate.get('root_technical_acceptance') is not True or not gate.get('fresh_sol_review') or not gate.get('remarks_delivered_to_user') or
        proposal.get('approval') is not True or proposal['proposed_new_series']['total_wall_seconds']!=NEW_BUDGET_SECONDS or
        proposal['proposed_new_series']['maximum_actual_fits']!=363 or
        not 0<gate.get('maximum_actual_fits',0)<=363):raise RuntimeError('Explicit exact new-series budget/PRE/technical/user gate required')
    authority=dict(series_id=NEW_SERIES_ID,packet_sha256=packet_sha,budget_proposal_sha256=gate['budget_proposal_sha256'],
        original_budget_sha256=digest(CACHE/'budget.json'),original_pilot_launch_sha256=digest(CACHE/'pilot-launch.json'),original_pilot_receipt_sha256=digest(CACHE/'pilot-receipt.json'))
    budget_path=CACHE/NEW_SERIES_ID/'budget.json'
    if budget_path.exists():
        budget=read(budget_path)
        if budget['authority']['packet_sha256']!=packet_sha:
            validate_technical_rebind(budget)
            authority['packet_sha256']=budget['authority']['packet_sha256']
    return authority
def validate_technical_rebind(budget):
    """New guard hashes may bind the consumed series, never replace its clock."""
    gate=read(CACHE/'root-technical-rebind-gate.json');lineage_path=CACHE/NEW_SERIES_ID/'core-technical-lineage.json';lineage=read(lineage_path)
    exact_review=gate.get('fresh_exact_code_PRE') is True
    delta=lineage.get('post_review_technical_delta',{})
    accepted_delta=(gate.get('fresh_exact_code_PRE') is False and gate.get('root_accepted_tested_technical_delta') is True and
        bool(delta) and gate.get('fresh_reviewed_base_packet_sha256')==delta.get('previous_packet_sha256') and
        gate.get('technical_delta_sha256')==delta.get('parent_timeout_delta_sha256') and
        gate.get('integrated_CPU_test_receipt_sha256')==delta.get('integrated_actual_CPU_timeout_terminal_finalization_tests_sha256'))
    if accepted_delta and (digest(series_file('core-timeout-parent-delta.diff'))!=gate['technical_delta_sha256'] or
        digest(series_file('core-guard-tests.json'))!=gate['integrated_CPU_test_receipt_sha256']):raise RuntimeError('Accepted tested technical delta bytes changed')
    if (digest(CACHE/NEW_SERIES_ID/'budget.json')!=CONSUMED_BUDGET_SHA or budget['authority']['packet_sha256']!=ANCHORED_PACKET_SHA or
        gate.get('approved') is not True or gate.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json') or
        gate.get('lineage_sha256')!=digest(lineage_path) or gate.get('consumed_budget_sha256')!=CONSUMED_BUDGET_SHA or
        gate.get('anchored_packet_sha256')!=ANCHORED_PACKET_SHA or gate.get('root_technical_acceptance') is not True or
        not (exact_review or accepted_delta) or gate.get('remarks_delivered_to_user') is not True or
        lineage.get('anchored_packet_sha256')!=ANCHORED_PACKET_SHA or lineage.get('consumed_budget_sha256')!=CONSUMED_BUDGET_SHA or
        lineage.get('core_proposal_sha256')!=CORE_PROPOSAL_SHA or lineage.get('new_code_hashes')!=code_hashes() or
        lineage.get('unchanged_scientific_method') is not True):raise RuntimeError('Explicit exact technical rebind of unchanged consumed budget required')
    return lineage

def require_core_scope(cfg=None,context=None,dispatch=None,packet=None,finalizing=False):
    if dispatch not in (None,'study','finalize'):raise RuntimeError('Core-only gate rejects adaptive/round-packets dispatch')
    packet=packet or read(CACHE/'neutral-pre-review-packet.json');proposal_path=series_file('core8-resource-proposal.json');proposal=read(proposal_path)
    gate=read(CACHE/'root-resource-gate.json');run=read(CACHE/'root-run-gate.json')
    ordered=[next(c for c in packet['candidates'] if c['name']==name) for name in CORE_NAMES]
    if (digest(proposal_path)!=CORE_PROPOSAL_SHA or proposal['concrete_workload']['candidate_names']!=CORE_NAMES or
        proposal['unchanged_train_only_method']['configs']!=packet['candidates'] or
        gate.get('core_proposal_sha256')!=CORE_PROPOSAL_SHA or gate.get('candidate_names')!=CORE_NAMES or
        gate.get('candidate_configs')!=ordered or gate.get('adaptive_authorized') is not False or
        gate.get('scope')!='fixed_core8_best_effort_completed_endpoint_prefix' or
        gate.get('maximum_actual_fits')!=323 or run.get('maximum_actual_fits')!=323 or
        run.get('allowed_stages')!=['study','finalize'] or gate.get('cost_policy')!=core_cost_policy()):raise RuntimeError('Exact core proposal/config/order/MAX323/adaptive prohibition/cost policy gate required')
    if cfg is not None and cfg not in ordered:raise RuntimeError('Unlisted or modified fixed core config rejected')
    if context is not None and (context.get('stage') not in ('study','outer_refit') or context.get('outer_fold') not in range(1,11) or
        (context['stage']=='study' and context.get('inner_fold') not in (1,2,3)) or (context['stage']=='outer_refit' and context.get('inner_fold') is not None)):
        raise RuntimeError('Core fit stage/fold outside fixed scope')
    paths=list((CACHE/'fits').glob('*/receipt.json'));logical=set();pilot_count=0;expected_code=code_hashes()
    if len(paths)>323:raise RuntimeError('Actual fit count exceeds core323 scope')
    for path in paths:
        receipt=read(path);identity=receipt['identity'];actual=identity['config'];ctx=identity['context']
        if ctx['stage']=='pilot':
            pilot_count+=1
            if actual not in packet['pilot']['configs'] or ctx!=dict(stage='pilot',outer_fold=1,inner_fold=1):raise RuntimeError('Consumed pilot outside reviewed scope')
            continue
        if (actual not in ordered or ctx['stage'] not in ('study','outer_refit') or identity.get('code_hashes')!=expected_code or
            ctx.get('outer_fold') not in range(1,11) or (ctx['stage']=='study' and ctx.get('inner_fold') not in (1,2,3)) or
            (ctx['stage']=='outer_refit' and ctx.get('inner_fold') is not None)):raise RuntimeError('Prior actual fit outside exact core config/stage/code/fold scope')
        key=(actual['name'],ctx['stage'],ctx.get('outer_fold'),ctx.get('inner_fold'))
        if key in logical:raise RuntimeError('Duplicate logical core fit/replay detected')
        logical.add(key)
    if pilot_count>3:raise RuntimeError('Consumed pilot ceiling exceeded')
    completed=[]
    for name in CORE_NAMES:
        path=CACHE/'sealed-outer'/name/'receipt.json'
        if path.exists():
            if read(path).get('status')!='complete_all10':raise RuntimeError('Partial endpoint receipt is not a completed OOF endpoint')
            completed.append(name)
    if completed!=CORE_NAMES[:len(completed)]:raise RuntimeError('Completed endpoints violate fixed prefix order')
    if series_file('core-terminal.json').exists() and not finalizing:raise RuntimeError('Core attempt terminal; scientific replay forbidden')
    launch=series_file('core-launch.json')
    if launch.exists():
        receipt=read(launch)
        if (receipt.get('resource_gate_sha256')!=digest(CACHE/'root-resource-gate.json') or receipt.get('run_gate_sha256')!=digest(CACHE/'root-run-gate.json') or
            receipt.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json') or receipt.get('core_proposal_sha256')!=CORE_PROPOSAL_SHA):raise RuntimeError('Consumed core gate replaced or mutated; no replay')
    return ordered

def core_cost_policy():
    return dict(version=1,inner_tail_floor_epochs=120,unknown_refit_floor_epochs=80,observed_epoch_tail_factor=1.5,cost_allowance=1.5,
        coordination_reserve_seconds=1800,final_reserve_seconds=3600,rate='max pilot/live completed p90 IO epoch rate normalized by actual train case count',
        admission='current complete10fold endpoint remaining stages only; remaining approved endpoints accounted separately;400epoch cap sensitivity recorded, never used to cut training')

class CoreResourceStop(RuntimeError):pass

def _p90(values):
    values=sorted(values);position=.9*(len(values)-1);lo=int(position);hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(position-lo)

def core_cost_forecast(name,now=None):
    """Read runtime/config/context only, never predictions or outer quality."""
    import math
    from research.phase_summary_predictor import inner_splits
    now=time.time() if now is None else now;budget=anchor_budget();packet=read(CACHE/'neutral-pre-review-packet.json');pilot=read(series_file('pilot-receipt.json'))
    data=snapshot();rows=data['rows'];policy=core_cost_policy();configs={c['name']:c for c in packet['candidates']}
    rates={};inner_epochs={};best_epochs={};setup=0;phase=0;pilot_cases={}
    for record in pilot['records']:
        kind=record['config']['vectors'];fit=read(CACHE/'fits'/record['attempt_id']/'receipt.json');history=record['diagnostics']['history']
        rates[kind]=_p90([x['epoch_seconds_including_io'] for x in history]);pilot_cases[kind]=len(fit['identity']['train_case_ids'])
        inner_epochs[kind]=len(history);best_epochs[kind]=record['diagnostics']['best_epoch']
        setup=max(setup,record['seconds']-sum(x['epoch_seconds_including_io'] for x in history));phase=max(phase,record['phase_prepare_seconds'])
    done=set();incomplete=[]
    for path in (CACHE/'fits').glob('*/receipt.json'):
        fit=read(path);identity=fit['identity'];ctx=identity['context'];cfg=identity['config']
        if ctx['stage']=='pilot':continue
        if cfg not in list(configs.values()) or ctx['stage'] not in ('study','outer_refit'):raise CoreResourceStop('Out-of-scope prior fit; no scientific replay')
        key=(cfg['name'],ctx['stage'],ctx['outer_fold'],ctx.get('inner_fold'))
        if fit['status']!='completed':incomplete.append(key);continue
        done.add(key);kind=cfg['vectors'];history=fit['diagnostics']['history'];scale=max(1,len(identity['train_case_ids'])/pilot_cases[kind])
        rates[kind]=max(rates[kind],_p90([x['epoch_seconds_including_io'] for x in history])/scale)
        setup=max(setup,fit['seconds']-sum(x['epoch_seconds_including_io'] for x in history))
        if ctx['stage']=='study':inner_epochs[kind]=max(inner_epochs[kind],len(history));best_epochs[kind]=max(best_epochs[kind],fit['diagnostics']['best_epoch'])
    if any(key[0]==name for key in incomplete):raise CoreResourceStop('Incomplete consumed fit for endpoint; checkpoint retained, no automatic retry')
    tasks={};completed=[]
    for candidate in CORE_NAMES:
        cfg=configs[candidate];kind=cfg['vectors'];expected_inner=min(cfg['max_epochs'],max(policy['inner_tail_floor_epochs'],math.ceil(inner_epochs[kind]*policy['observed_epoch_tail_factor'])))
        expected_refit=min(cfg['max_epochs'],max(policy['unknown_refit_floor_epochs'],math.ceil(best_epochs[kind]*policy['observed_epoch_tail_factor'])))
        cost=0;cap_cost=0;remaining_fits=0;counts={'inner':0,'refit':0,'known_exact_refit_epochs':[]}
        complete=read(CACHE/'sealed-outer'/candidate/'receipt.json') if (CACHE/'sealed-outer'/candidate/'receipt.json').exists() else None
        if complete is not None:
            if complete.get('status')!='complete_all10':raise CoreResourceStop('Partial endpoint cannot count as complete')
            completed.append(candidate);tasks[candidate]=dict(remaining_fits=0,estimated_seconds=0,cap_seconds=0);continue
        for fold in data['folds']:
            train=[i for i,r in enumerate(rows) if r['family_id'] in set(fold['train']+fold['validation'])]
            for j,(a,b) in enumerate(inner_splits(rows,train),1):
                key=(candidate,'study',fold['fold'],j)
                if key in done:continue
                scale=max(1,len(a)/pilot_cases[kind]);overhead=setup+(phase if cfg['phase'] else 0)
                cost+=rates[kind]*scale*expected_inner+overhead;cap_cost+=rates[kind]*scale*cfg['max_epochs']+overhead;remaining_fits+=1;counts['inner']+=1
            if (candidate,'outer_refit',fold['fold'],None) not in done:
                record_path=CACHE/'folds'/str(fold['fold'])/(candidate+'.json')
                exact=read(record_path).get('refit_epochs') if record_path.exists() else None
                if exact is not None and (not isinstance(exact,int) or not 1<=exact<=cfg['max_epochs']):raise CoreResourceStop('Invalid exact inner-derived refit epochs')
                epochs=exact if exact is not None else expected_refit;cap_epochs=exact if exact is not None else cfg['max_epochs']
                scale=max(1,len(train)/pilot_cases[kind]);overhead=setup+(phase if cfg['phase'] else 0)
                cost+=rates[kind]*scale*epochs+overhead;cap_cost+=rates[kind]*scale*cap_epochs+overhead;remaining_fits+=1;counts['refit']+=1
                if exact is not None:counts['known_exact_refit_epochs'].append(exact)
        tasks[candidate]=dict(remaining_fits=remaining_fits,estimated_seconds=cost*policy['cost_allowance'],cap_seconds=cap_cost*policy['cost_allowance'],inner_tail_estimate_epochs=expected_inner,unknown_refit_estimate_epochs=expected_refit,counts=counts)
    if completed!=CORE_NAMES[:len(completed)]:raise CoreResourceStop('Completed endpoints are not fixed-order prefix')
    target=tasks[name];scientific_remaining=budget['absolute_deadline_unix']-policy['final_reserve_seconds']-now
    return dict(endpoint=name,generated_unix=now,policy=policy,completed_endpoint_prefix=completed,tasks=tasks,live_normalized_epoch_p90_seconds=rates,live_max_setup_seconds=setup,phase_seconds=phase,
        current_endpoint_estimated_completion_seconds=target['estimated_seconds']+policy['coordination_reserve_seconds'],current_endpoint_cap_sensitivity_seconds=target['cap_seconds']+policy['coordination_reserve_seconds'],
        all_remaining_estimated_seconds=sum(t['estimated_seconds'] for t in tasks.values())+policy['coordination_reserve_seconds'],
        all_remaining_cap_sensitivity_seconds=sum(t['cap_seconds'] for t in tasks.values())+policy['coordination_reserve_seconds'],remaining_scientific_seconds=scientific_remaining,
        total_absolute_deadline_unix=budget['absolute_deadline_unix'],scientific_external_deadline_unix=budget['absolute_deadline_unix']-3600,final_reserve_seconds=3600,
        admit_current_endpoint=target['estimated_seconds']+policy['coordination_reserve_seconds']<scientific_remaining,empirical_estimate_not_upper_bound=True,outer_quality_read=False)

def admit_core_work(name,context=None):
    require_core_scope();forecast=core_cost_forecast(name);completed=forecast['completed_endpoint_prefix'];expected=CORE_NAMES[len(completed)] if len(completed)<len(CORE_NAMES) else None
    if name!=expected:raise CoreResourceStop('Endpoint/fit is not the next fixed-order incomplete endpoint')
    forecast['boundary']='before_fit' if context is not None else 'before_endpoint';forecast['context']=context
    with series_file('core-admission-ledger.jsonl').open('a',encoding='utf-8') as f:f.write(canonical(forecast)+'\n');f.flush();os.fsync(f.fileno())
    if not forecast['admit_current_endpoint']:raise CoreResourceStop('Updated train-runtime estimate cannot finish current endpoint before scientific cutoff')
    return forecast

def record_core_terminal(status,endpoint=None,error=None):
    complete=[name for name in CORE_NAMES if (CACHE/'sealed-outer'/name/'receipt.json').exists() and read(CACHE/'sealed-outer'/name/'receipt.json').get('status')=='complete_all10']
    if complete!=CORE_NAMES[:len(complete)]:raise RuntimeError('Final completed scope must be fixed-order prefix')
    partial=endpoint if endpoint is not None and any(read(p)['identity']['config']['name']==endpoint for p in (CACHE/'fits').glob('*/receipt.json')) else None
    value=dict(status=status,finished_unix=time.time(),completed_endpoint_prefix=complete,incomplete_endpoint=partial,refused_next_endpoint=endpoint if partial is None else None,
        omitted_endpoints=[name for name in CORE_NAMES if name not in complete],adaptive_omitted=True,error=error,complete_endpoint_metrics_only=True)
    reserve_file(series_file('core-terminal.json'),value);return value
def reserve_new_series():
    """Consume this explicitly approved series before any protected process launches."""
    require_gate('pilot');authority=budget_authority()
    if any((CACHE/'fits').glob('*/receipt.json')):raise RuntimeError('New series requires zero prior scientific fits; no replay of old attempts')
    started=time.time();b=dict(series_id=NEW_SERIES_ID,started_unix=started,absolute_deadline_unix=started+NEW_BUDGET_SECONDS,
        budget_seconds=NEW_BUDGET_SECONDS,final_reserve_seconds=3600,maximum_actual_fits=363,authority=authority,anchor='before first approved suspended launcher creation',automatic_extension=False,automatic_retry=False)
    return reserve_file(CACHE/NEW_SERIES_ID/'budget.json',b)
def pilot_folder(budget,folder):return Path(folder)/NEW_SERIES_ID if budget.get('series_id')==NEW_SERIES_ID else Path(folder)
def pilot_deadline(budget,launched_unix):return min(budget['absolute_deadline_unix']-3600,launched_unix+3600)
def reserve_pilot(budget,packet_sha,folder=CACHE,now=None):
    launched=time.time() if now is None else now
    value=dict(status='reserved_single_pilot_launch',launched_unix=launched,hard_deadline_unix=pilot_deadline(budget,launched),
        budget=budget,packet_sha256=packet_sha,pilot_wall_seconds=3600,automatic_retry_or_reanchor=False)
    if value['hard_deadline_unix']<=launched:raise TimeoutError('No pilot time remains before final reserve')
    return reserve_file(pilot_folder(budget,folder)/'pilot-launch.json',value)
def load_pilot(budget,packet_sha,folder=CACHE):
    value=read(pilot_folder(budget,folder)/'pilot-launch.json')
    if (value['budget']!=budget or value['packet_sha256']!=packet_sha or value['automatic_retry_or_reanchor'] is not False or
        value['hard_deadline_unix']!=pilot_deadline(budget,value['launched_unix']) or value['pilot_wall_seconds']!=3600):raise RuntimeError('Immutable pilot launch/deadline differs')
    return value
class Limit:
    def __init__(self,deadline,reserve_seconds=3600,check_stop=True):self.deadline=deadline;self.reserve_seconds=reserve_seconds;self.check_stop=check_stop
    def check(self,reserve=None):
        reserve=self.reserve_seconds if reserve is None else reserve
        if self.check_stop and (CACHE/'STOP').exists():raise RuntimeError('Owned STOP requested')
        if time.time()+reserve>=self.deadline:raise TimeoutError('Owned stage deadline/final reserve reached')
def require_pilot_child():
    packet_sha=digest(CACHE/'neutral-pre-review-packet.json');budget=anchor_budget();launch=read(series_file('pilot-launch.json'))
    if launch['packet_sha256']!=packet_sha:
        recovery=read(CACHE/'pilot-recovery-launch.json')
        if recovery['new_packet_sha256']!=packet_sha or recovery['original_pilot_launch_sha256']!=digest(CACHE/'pilot-launch.json'):raise RuntimeError('Recovery must bind unchanged original pilot launch')
        value=load_pilot(budget,launch['packet_sha256'])
    else:value=load_pilot(budget,packet_sha)
    s=read(series_file('supervisor.json'));evidence=verify_runtime(s,value['hard_deadline_unix'],packet_sha)
    save(series_file('pilot-runtime-membership.json'),evidence)
    return value
def require_study_child():
    budget=anchor_budget();packet_sha=digest(CACHE/'neutral-pre-review-packet.json')
    return verify_runtime(read(series_file('supervisor.json')),budget['absolute_deadline_unix']-3600,packet_sha,stage='study')

def named_owned_job():
    """Copy the established kill-on-close limits into a unique named Job."""
    from research.geometry_gru_support import WindowsTrainingJob
    import uuid
    job=WindowsTrainingJob();name='Local\\AIMO-saved-vectors-'+uuid.uuid4().hex
    c,w,k=job.c,job.w,job.kernel;size=w.DWORD()
    class BasicLimits(c.Structure):
        _fields_=[('user',c.c_int64),('job_user',c.c_int64),('flags',w.DWORD),('min_ws',c.c_size_t),('max_ws',c.c_size_t),('active',w.DWORD),('affinity',c.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]
    class ExtendedLimits(c.Structure):
        _fields_=[('basic',BasicLimits),('io',c.c_uint64*6),('process_memory',c.c_size_t),('job_memory',c.c_size_t),('peak_process',c.c_size_t),('peak_job',c.c_size_t)]
    buffer=c.create_string_buffer(c.sizeof(ExtendedLimits))
    if not k.QueryInformationJobObject(job.handle,9,buffer,len(buffer),c.byref(size)):job.close();raise c.WinError(c.get_last_error())
    named=k.CreateJobObjectW(None,name)
    if not named:raise c.WinError(c.get_last_error())
    if not k.SetInformationJobObject(named,9,buffer,size.value):k.CloseHandle(named);raise c.WinError(c.get_last_error())
    k.CloseHandle(job.handle);job.handle=named
    return job,name

def named_job_member(job_name,pid=None):
    import ctypes
    from ctypes import wintypes as w
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenJobObjectW.argtypes=[w.DWORD,w.BOOL,w.LPCWSTR];kernel.OpenJobObjectW.restype=w.HANDLE
    kernel.GetCurrentProcess.restype=w.HANDLE
    kernel.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];kernel.OpenProcess.restype=w.HANDLE
    kernel.IsProcessInJob.argtypes=[w.HANDLE,w.HANDLE,ctypes.POINTER(w.BOOL)];kernel.IsProcessInJob.restype=w.BOOL
    kernel.CloseHandle.argtypes=[w.HANDLE]
    job=kernel.OpenJobObjectW(4,False,job_name)
    if not job:raise RuntimeError('Exact named owned Job unavailable')
    process=kernel.GetCurrentProcess() if pid is None else kernel.OpenProcess(0x1000,False,pid)
    if not process:kernel.CloseHandle(job);raise RuntimeError('Runtime process handle unavailable')
    try:
        result=w.BOOL()
        if not kernel.IsProcessInJob(process,job,ctypes.byref(result)):raise ctypes.WinError(ctypes.get_last_error())
        return bool(result.value)
    finally:
        if pid is not None:kernel.CloseHandle(process)
        kernel.CloseHandle(job)

def verify_runtime(receipt,deadline,packet_sha,stage='pilot'):
    import psutil
    now=time.time();current=psutil.Process(os.getpid());supervisor=psutil.Process(receipt['supervisor_pid'])
    def same_path(a,b):return os.path.normcase(str(Path(a).resolve()))==os.path.normcase(str(Path(b).resolve()))
    if (receipt.get('stage')!=stage or receipt.get('status')!='running' or receipt.get('packet_sha256')!=packet_sha or
        receipt['hard_deadline_unix']!=deadline or now>=deadline or
        abs(supervisor.create_time()-receipt['supervisor_creation_unix'])>.001 or
        not windows_process_running(supervisor.pid) or not same_path(supervisor.exe(),receipt['supervisor_executable']) or
        not same_path(sys.executable,receipt['expected_python_executable']) or
        not same_path(current.exe(),receipt['expected_runtime_executable']) or
        not named_job_member(receipt['owned_job_name'])):raise RuntimeError('Runtime not in exact live bound supervisor Job/deadline')
    runtime_created=current.create_time();launcher_pid=receipt['child_pid'];launcher_alive=False
    if os.getpid()!=launcher_pid and os.getppid()!=launcher_pid:raise RuntimeError('Runtime ancestry does not match suspended assigned launcher')
    if os.getpid()==launcher_pid and os.getppid()!=receipt['supervisor_pid']:raise RuntimeError('Direct runtime parent differs from bound supervisor')
    if runtime_created<receipt['launcher_creation_unix']-.001 or runtime_created>deadline:raise RuntimeError('Runtime creation outside bound launcher/deadline')
    try:
        launcher=psutil.Process(launcher_pid);launcher_alive=windows_process_running(launcher_pid)
        if abs(launcher.create_time()-receipt['launcher_creation_unix'])>.001:raise RuntimeError('Launcher PID reused')
        if launcher_alive and (launcher.ppid()!=receipt['supervisor_pid'] or not same_path(launcher.exe(),receipt['launcher_executable']) or
            not named_job_member(receipt['owned_job_name'],launcher_pid)):raise RuntimeError('Launcher ancestry changed or outside exact owned Job')
    except psutil.NoSuchProcess:
        # Windows preserves inherited parent PID after parent exit. Exact named
        # Job membership and recorded before-resume creation bind this survivor.
        launcher_alive=False
    return dict(runtime_pid=os.getpid(),runtime_parent_pid=os.getppid(),runtime_creation_unix=runtime_created,launcher_pid=launcher_pid,launcher_alive=launcher_alive,
        exact_named_job_membership=True,owned_job_name=receipt['owned_job_name'],supervisor_pid=receipt['supervisor_pid'],supervisor_creation_unix=receipt['supervisor_creation_unix'],hard_deadline_unix=deadline,packet_sha256=packet_sha)

def windows_process_running(pid):
    """An exited Windows process may remain visible while a Popen handle is open."""
    import ctypes
    from ctypes import wintypes as w
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];k.OpenProcess.restype=w.HANDLE
    k.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD];k.WaitForSingleObject.restype=w.DWORD
    k.CloseHandle.argtypes=[w.HANDLE]
    handle=k.OpenProcess(0x100000,False,pid)
    if not handle:
        if ctypes.get_last_error()==87:return False
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result=k.WaitForSingleObject(handle,0)
        if result not in (0,258):raise RuntimeError('Process lifetime query failed')
        return result==258
    finally:k.CloseHandle(handle)

def runtime_receipt(process,job_name,deadline,packet_sha,stage='pilot',python_executable=None,runtime_executable=None):
    """Record identity while the launcher is suspended, before it can read this file."""
    import psutil
    owner=psutil.Process(os.getpid());launcher=psutil.Process(process.pid)
    if launcher.ppid()!=owner.pid:raise RuntimeError('Suspended launcher has unexpected parent')
    return dict(status='running',stage=stage,supervisor_pid=owner.pid,supervisor_creation_unix=owner.create_time(),supervisor_executable=owner.exe(),
        child_pid=process.pid,launcher_creation_unix=launcher.create_time(),launcher_executable=launcher.exe(),
        expected_python_executable=str(Path(python_executable or sys.executable).resolve()),
        expected_runtime_executable=str(Path(runtime_executable or sys._base_executable).resolve()),
        packet_sha256=packet_sha,owned_job_name=job_name,hard_deadline_unix=deadline)

def wait_owned_stage(process,deadline,job):
    """Launcher exit does not end supervision while owned descendants remain."""
    while job.active_processes():
        if time.time()>=deadline:
            job.terminate();process.wait(timeout=30)
            return dict(status='hard_timeout',returncode=process.returncode,finished_unix=time.time(),owned_job_active_after_kill=job.active_processes())
        time.sleep(min(.1,max(.001,deadline-time.time())))
    process.wait(timeout=30)
    return dict(status='exited',returncode=process.returncode,finished_unix=time.time(),owned_job_active_after_exit=0)
def adaptive_identity(folder,fold_id,expected_code):
    folder=Path(folder);packet=read(folder/'adaptive-neutral.json');gate=read(folder/'root-adaptive-gate.json');proposal=read(folder/'adaptive-proposal.json')
    cfg=gate['config'];base=next(r['config'] for r in packet['fixed_inner_records'] if r['config']['name']==gate['base_name'])
    changed=[k for k in set(cfg)|set(base) if k!='name' and cfg.get(k)!=base.get(k)]
    proposer=gate.get('proposer_identity');critic=gate.get('critic_identity')
    if (gate.get('approved') is not True or not gate.get('fresh_proposer') or not gate.get('different_fresh_critic') or
        not isinstance(proposer,str) or not proposer or not isinstance(critic,str) or not critic or proposer==critic or
        gate.get('outer_fold')!=fold_id or packet.get('outer_fold')!=fold_id or gate.get('code_hashes')!=expected_code or packet.get('code_hashes')!=expected_code or
        gate.get('packet_sha256')!=digest(folder/'adaptive-neutral.json') or
        gate.get('proposal_sha256')!=digest(folder/'adaptive-proposal.json') or gate.get('critic_review_sha256')!=digest(folder/'adaptive-critic-review.md') or
        proposal.get('config')!=cfg or proposal.get('base_name')!=gate['base_name'] or proposal.get('outer_fold')!=fold_id or
        proposal.get('proposer_identity')!=proposer or proposal.get('packet_sha256')!=gate['packet_sha256'] or proposal.get('code_hashes')!=expected_code or
        len(changed)!=1 or any(k not in packet['allowed_moves'] or cfg[k] not in packet['allowed_moves'][k] for k in changed)):
        raise RuntimeError('Exact one-coordinate fold-local proposal/code/reviewer gate required')
    return dict(outer_fold=fold_id,config=cfg,base_name=gate['base_name'],code_hashes=expected_code,packet_sha256=gate['packet_sha256'],
        gate_sha256=digest(folder/'root-adaptive-gate.json'),proposal_sha256=gate['proposal_sha256'],critic_review_sha256=gate['critic_review_sha256'],proposer_identity=proposer,critic_identity=critic)
def adaptive_event(folder,value):
    with (Path(folder)/'adaptive-ledger.jsonl').open('a',encoding='utf-8') as f:
        f.write(canonical(value)+'\n');f.flush();os.fsync(f.fileno())
def reserve_adaptive(folder,fold_id,expected_code):
    folder=Path(folder)
    if (folder/'adaptive-reservation.json').exists():raise RuntimeError('Fold adaptive round consumed/reserved; replacement gate/replay cannot create a new round')
    identity=adaptive_identity(folder,fold_id,expected_code);key=hashlib.sha256(canonical(identity).encode()).hexdigest()
    value=dict(status='reserved',reservation_id=key,identity=identity,owner_pid=os.getpid(),reserved_unix=time.time(),automatic_retry=False)
    reserve_file(folder/'adaptive-reservation.json',value);adaptive_event(folder,value);return value
def require_adaptive_fit(folder,context,cfg):
    reservation=read(Path(folder)/'adaptive-reservation.json');actual=adaptive_identity(folder,context['outer_fold'],code_hashes())
    if (reservation['identity']!=actual or reservation['identity']['config']!=cfg or reservation['reservation_id']!=context.get('adaptive_reservation_id') or
        reservation['owner_pid']!=os.getpid() or reservation.get('automatic_retry') is not False or
        (Path(folder)/'adaptive-terminal.json').exists()):raise RuntimeError('Adaptive consumed reservation/config changed, replay or terminal round; fit denied')
def finish_adaptive(folder,reservation,status,error=None):
    value=dict(status=status,reservation_id=reservation['reservation_id'],finished_unix=time.time(),error=error)
    reserve_file(Path(folder)/'adaptive-terminal.json',value);adaptive_event(folder,value)
def gpu_gate():
    import torch
    free,total=torch.cuda.mem_get_info();reserve=2500*1024**2
    if free<=reserve:raise RuntimeError('2500MiB GPU reserve unavailable')
    torch.cuda.set_per_process_memory_fraction((free-reserve)/total)
    return dict(free_bytes=free,total_bytes=total,reserve_bytes=reserve)
def cleanup_owned(process,job,assigned):
    """A suspended unassigned child cannot be reached through the Job."""
    try:
        if process is not None and process.poll() is None:
            if assigned:job.terminate()
            else:process.kill()
            process.wait(timeout=30)
    finally:
        job.terminate();job.close()
def reserve_pilot_recovery(budget,packet_sha):
    gate=read(CACHE/'pilot-recovery-gate.json');launch=load_pilot(budget,read(CACHE/'pilot-launch.json')['packet_sha256'])
    if (gate.get('approved') is not True or gate.get('new_packet_sha256')!=packet_sha or
        gate.get('original_pilot_launch_sha256')!=digest(CACHE/'pilot-launch.json') or
        gate.get('original_budget_sha256')!=digest(CACHE/'budget.json') or
        gate.get('original_hard_deadline_unix')!=launch['hard_deadline_unix'] or
        gate.get('failed_launch_sha256')!=digest(CACHE/'launcher-recovery-history/supervisor.json') or
        not gate.get('root_technical_acceptance') or not gate.get('remarks_delivered_to_user') or
        gate.get('runtime_guard_test_sha256')!=digest(CACHE/'runtime-guard-tests.json') or
        any((CACHE/'fits').glob('*/receipt.json')) or time.time()>=launch['hard_deadline_unix']):raise RuntimeError('Explicit root-bound same-window recovery required; no new anchor')
    value=dict(status='reserved_one_explicit_same_window_recovery',new_packet_sha256=packet_sha,original_pilot_launch_sha256=digest(CACHE/'pilot-launch.json'),
        original_budget_sha256=digest(CACHE/'budget.json'),hard_deadline_unix=launch['hard_deadline_unix'],recovery_gate_sha256=digest(CACHE/'pilot-recovery-gate.json'),reserved_unix=time.time(),automatic_retry=False)
    return reserve_file(CACHE/'pilot-recovery-launch.json',value)
def supervised(command,stage):
    from research.geometry_gru_support import process_alive
    import psutil
    require_gate(stage)
    if stage!='pilot':require_core_scope(dispatch=command[0])
    for p in (CACHE/'supervisor.json',CACHE/NEW_SERIES_ID/'supervisor.json'):
        if p.exists() and any(process_alive(read(p).get(k)) for k in ('supervisor_pid','child_pid')):raise RuntimeError('Owned process already live')
    if stage=='pilot':
        b=reserve_new_series();deadline=reserve_pilot(b,digest(CACHE/'neutral-pre-review-packet.json'),CACHE)['hard_deadline_unix']
    else:
        b=anchor_budget();deadline=b['absolute_deadline_unix']-3600
        reserve_file(series_file('core-launch.json'),dict(status='reserved_single_core_launch',reserved_unix=time.time(),automatic_retry=False,
            packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),core_proposal_sha256=CORE_PROPOSAL_SHA,consumed_budget_sha256=digest(series_file('budget.json')),
            resource_gate_sha256=digest(CACHE/'root-resource-gate.json'),run_gate_sha256=digest(CACHE/'root-run-gate.json'),scientific_external_deadline_unix=deadline))
    Limit(deadline,reserve_seconds=0).check();p=series_file('supervisor.json')
    job,job_name=named_owned_job();proc=None;assigned=False;receipt={}
    with series_file('run.log').open('a',encoding='utf-8') as log:
        try:
            proc=subprocess.Popen([sys.executable,'-m','research.saved_vectors_experiment']+command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            receipt=runtime_receipt(proc,job_name,deadline,digest(CACHE/'neutral-pre-review-packet.json'),stage)
            receipt['original_series_deadline_unix']=b['absolute_deadline_unix']
            save(p,receipt)
            owned=job.assign_and_resume(proc)
            assigned=True
            receipt['windows_job']=owned
            save(p,receipt);receipt.update(wait_owned_stage(proc,deadline,job))
            if receipt['status']=='hard_timeout':
                for fitpath in (CACHE/'fits').glob('*/receipt.json'):
                    fitreceipt=read(fitpath)
                    if fitreceipt['status']=='started':
                        fitreceipt.update(status='interrupted_external_stage_deadline',finished_unix=time.time(),stage_deadline_unix=deadline)
                        save(fitpath,fitreceipt)
                if command[0]=='adaptive':
                    fold_id=int(command[command.index('--fold')+1]);folder=CACHE/'folds'/str(fold_id)
                    if (folder/'adaptive-reservation.json').exists() and not (folder/'adaptive-terminal.json').exists():
                        reservation=read(folder/'adaptive-reservation.json')
                        finish_adaptive(folder,reservation,'interrupted_consumed_round','Owned external stage timeout; checkpoints retained')
        except BaseException as error:
            receipt.update(status='failed_supervisor_or_assignment',error=str(error),child_pid=proc.pid if proc is not None else None,child_assigned=assigned);raise
        finally:
            cleanup_owned(proc,job,assigned);receipt['owned_job_cleanup_complete']=True;save(p,receipt)
            if stage=='study' and receipt.get('status')=='hard_timeout':
                # The killed child cannot write its cooperative terminal. Only
                # the cleaned-up parent may fill this missing series receipt.
                terminal=series_file('core-terminal.json')
                if not terminal.exists():
                    completed=[name for name in CORE_NAMES if (CACHE/'sealed-outer'/name/'receipt.json').exists() and read(CACHE/'sealed-outer'/name/'receipt.json').get('status')=='complete_all10']
                    next_name=CORE_NAMES[len(completed)] if len(completed)<len(CORE_NAMES) else None
                    record_core_terminal('stopped_external_stage_deadline_completed_prefix_only',next_name,'Owned Job hard timeout; child cleaned up; partial checkpoints retained')
                receipt['core_terminal_sha256']=digest(terminal);save(p,receipt)
    return receipt
