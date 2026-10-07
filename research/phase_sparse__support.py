"""Owned new-stage files; read-only original budget and ancestor history."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time,types,uuid
from pathlib import Path
from research.feature_fragments__support import (
    FREEZE,FREEZE_SHA,SOURCE,PRIOR,JOB_SOURCE,ORIGINAL_BUDGET_SHA,
    ORIGINAL_START,ORIGINAL_END,FINAL_RESERVE_SECONDS,GPU_RESERVE_BYTES,
    file_snapshot,digest,stamp,rows_for,snapshot,case_dir,diagnostic_job)

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.runtime/phase-sparse-fragments-v1'
STUDY=ROOT/'experiments/phase-sparse-continuation-v1'
PLAN=STUDY/'PLAN_RU.md'
ANCESTOR_ROOT=Path('C:/Users/urako/.codex/worktrees/feature-fragments-gru/AIMO-Interpretability-Challenge-2026')
ANCESTOR_CACHE=ANCESTOR_ROOT/'.runtime/feature-fragments-gru-v1'
BUDGET_PATH=ANCESTOR_CACHE/'budget.json'
NEW_BUDGET_SECONDS=61200
ACCEPTED_ROOT=Path('C:/Users/urako/.codex/worktrees/phase-sparse-fragments/AIMO-Interpretability-Challenge-2026')
ACCEPTED_CACHE=ACCEPTED_ROOT/'.runtime/phase-sparse-fragments-v1'
ACCEPTED_PLAN=ACCEPTED_CACHE/'diagnostic/plan02'
RESOURCE_CACHE=ACCEPTED_CACHE
NEW_BUDGET_PATH=ACCEPTED_CACHE/'budget.json'
PROPOSAL_PATH=ACCEPTED_CACHE/'budget-proposal.json'
CONTINUATION_BUDGET_SHA='caf89edec6a590f8d71d40b6cbd7159f467c0916cb2b64191601b1aaa5f202ac'
PILOT_SECONDS=1800
CODE=[ROOT/'research'/('phase_sparse_'+n+'.py') for n in ('features','predictor','experiment','_support')]
DEPENDENCIES=[ROOT/'research'/('feature_fragments_'+n+'.py') for n in ('features','predictor','experiment','_support')]
EXPECTED_DEPENDENCIES=['148c22c1081d02ea84dd95c02a35e55c4bd3dcb610fc9a7d8fe264590f223a56',
    '7d1fed3ee4132cecd6fcca6f7b930c210726c204619eec9de908859cbd43c056',
    '19258f2fa85a8f10ee55118b8ab3731efafa5ef8aadaddd0731ae9726462b1c7',
    '238f1c94f5cc65a483df5176c124321311fafb847b1dbc3bb1da0955bc3ac4f4']
ACCEPTED_GIT_DEPENDENCIES=['c22ad4a110f984ffde7b8504613b6fbc96b85f72cc8cc38e2791fd606704566d',
    '454f8f1168ce9c4d5830405e897de021c4d1ae1967ce698057b789a9931197df',
    *EXPECTED_DEPENDENCIES[2:]]

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path).resolve()
    if not any(path.is_relative_to(p.resolve()) for p in (CACHE,STUDY)):raise RuntimeError('Write outside new owned stage')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)
def code_hashes():return {str(p.relative_to(ROOT)):digest(p) for p in CODE}
def stage_dir(stage):
    if stage not in ('pilot','diagnostic'):raise RuntimeError('Unapproved stage')
    if diagnostic_plan_active():
        if stage!='diagnostic':raise RuntimeError('Diagnostic plan cannot authorize pilot')
        return CACHE/'diagnostic'/attempt_id()
    if recovery_active():
        if stage!='pilot':raise RuntimeError('Recovery allows timing pilot only')
        return CACHE/'pilot'/'recovery01'
    return CACHE/stage

def attempt_id():
    value=os.environ.get('PHASE_SPARSE_ATTEMPT','plan03')
    if value not in ('initial','recovery01','plan01','plan02','plan03'):raise RuntimeError('Unknown owned attempt')
    return value

def recovery_active():return attempt_id()=='recovery01'
def diagnostic_plan_active():return attempt_id() in ('plan01','plan02','plan03')
def continuation_active():return attempt_id()=='plan03'
def record_stop(reason):
    CACHE.mkdir(parents=True,exist_ok=True)
    try:
        with (CACHE/'STOP').open('x',encoding='utf-8') as f:f.write(str(reason)+'\n')
    except FileExistsError:pass
def budget():
    b,_=file_snapshot(BUDGET_PATH,ORIGINAL_BUDGET_SHA)
    if (b['started_unix']!=ORIGINAL_START or b['absolute_deadline_unix']!=ORIGINAL_END
        or b['budget_seconds']!=43200 or b['final_reserve_seconds']!=3600):raise RuntimeError('Immutable original budget required')
    return b

def budget_proposal():
    return dict(status='UNANCHORED',stage='phase-sparse-fragments-v1',budget_seconds=NEW_BUDGET_SECONDS,
        final_reserve_seconds=FINAL_RESERVE_SECONDS,scientific_seconds=NEW_BUDGET_SECONDS-FINAL_RESERVE_SECONDS,
        authority='direct USER: увеличить эти 6 часов до 17 часов',
        interpretation='new stage total17h including final1h; anchor first reviewed protected pilot',
        ancestor_budget_sha256=ORIGINAL_BUDGET_SHA,ancestor_started_unix=ORIGINAL_START,
        ancestor_absolute_deadline_unix=ORIGINAL_END,ancestor_scientific_end_unix=ORIGINAL_END-FINAL_RESERVE_SECONDS,
        ancestor_bytes_preserved=True,automatic_extension=False,started_unix=None,
        absolute_deadline_unix=None,scientific_end_unix=None)

def stage_budget():
    b,e=file_snapshot(NEW_BUDGET_PATH)
    proposal,pe=file_snapshot(PROPOSAL_PATH)
    if proposal!=budget_proposal():raise RuntimeError('Exact new budget proposal required')
    start=b.get('started_unix')
    if (b.get('status')!='ANCHORED' or b.get('budget_seconds')!=NEW_BUDGET_SECONDS
        or b.get('final_reserve_seconds')!=FINAL_RESERVE_SECONDS or not isinstance(start,(int,float))
        or not np_finite(start) or b.get('proposal_sha256')!=pe['sha256']
        or b.get('ancestor_budget_sha256')!=ORIGINAL_BUDGET_SHA
        or b.get('absolute_deadline_unix')!=start+NEW_BUDGET_SECONDS
        or b.get('scientific_end_unix')!=start+NEW_BUDGET_SECONDS-FINAL_RESERVE_SECONDS
        or b.get('anchor_stage')!='pilot' or b.get('automatic_extension') is not False):
        raise RuntimeError('Immutable first-pilot new budget required')
    budget();return b,e

def np_finite(value):
    import math
    return math.isfinite(value)

def science_end():return stage_budget()[0]['scientific_end_unix']

def anchor_budget(started,packet):
    if continuation_active():raise RuntimeError('Continuation cannot reanchor the original budget')
    if NEW_BUDGET_PATH.exists():raise RuntimeError('No budget reanchor or replay')
    proposal,pe=file_snapshot(PROPOSAL_PATH)
    if proposal!=budget_proposal():raise RuntimeError('Unreviewed new budget proposal')
    b=dict(status='ANCHORED',anchor_stage='pilot',started_unix=started,
        budget_seconds=NEW_BUDGET_SECONDS,final_reserve_seconds=FINAL_RESERVE_SECONDS,
        absolute_deadline_unix=started+NEW_BUDGET_SECONDS,
        scientific_end_unix=started+NEW_BUDGET_SECONDS-FINAL_RESERVE_SECONDS,
        proposal_sha256=pe['sha256'],ancestor_budget_sha256=ORIGINAL_BUDGET_SHA,
        packet_sha256=packet['_packet_sha'],automatic_extension=False)
    with NEW_BUDGET_PATH.open('x',encoding='utf-8') as f:f.write(json.dumps(b,indent=2)+'\n')
    return b

def require_gate(stage,allow_STOP=False):
    if continuation_active():return require_continuation_gate(stage,allow_STOP)
    raise RuntimeError('Accepted earlier attempts are read-only; continuation plan03 only')
    if diagnostic_plan_active():return require_diagnostic_gate(stage,allow_STOP)
    if recovery_active():return require_recovery_gate(stage,allow_STOP)
    packet,pe=file_snapshot(CACHE/'neutral-pre-packet.json')
    scope,se=file_snapshot(CACHE/'scope.json',packet['scope_sha256'])
    manifest,me=file_snapshot(CACHE/'stage-manifest.json',packet['stage_manifest_sha256'])
    checks,ce=file_snapshot(CACHE/'CPU-checks.json',packet['CPU_checks_sha256'])
    _,be=file_snapshot(BUDGET_PATH,ORIGINAL_BUDGET_SHA)
    proposal,pbe=file_snapshot(PROPOSAL_PATH,packet['budget_proposal_sha256'])
    _,ple=file_snapshot(PLAN,packet['plan_sha256'],False)
    helper,he=file_snapshot(JOB_SOURCE,packet['job_source_sha256'],False)
    review,re=file_snapshot(CACHE/'fresh-pre-review.json')
    gate,ge=file_snapshot(stage_dir(stage)/'root-run-gate.json')
    from research.phase_sparse_experiment import validate_scope
    validate_scope(scope)
    budget()
    if proposal!=budget_proposal():raise RuntimeError('Exact USER authorized unanchored proposal required')
    if (packet['code_hashes']!=code_hashes() or packet['budget_sha256']!=ORIGINAL_BUDGET_SHA
        or digest(FREEZE)!=FREEZE_SHA or packet['input_freeze_sha256']!=FREEZE_SHA
        or checks['source_code_hashes']!=code_hashes() or checks['failures'] or checks['errors']):
        raise RuntimeError('Exact source/data/CPU lineage required')
    if [digest(p) for p in DEPENDENCIES]!=EXPECTED_DEPENDENCIES:raise RuntimeError('Ancestor dependency mutation')
    if not (review.get('packet_sha256')==pe['sha256'] and review.get('model')=='GPT-6.1 Sol'
        and review.get('history')=='fork_none' and str(review.get('verdict','')).startswith(('READY','PASS','APPROVE'))
        and stage in review.get('allowed_stages',[]) and gate.get('approved') is True
        and gate.get('stage')==stage and gate.get('packet_sha256')==pe['sha256']
        and gate.get('fresh_review_sha256')==re['sha256'] and gate.get('remarks_delivered_to_user') is True
        and gate.get('ancestor_budget_sha256')==ORIGINAL_BUDGET_SHA
        and gate.get('budget_proposal_sha256')==pbe['sha256'] and gate.get('new17h_total_authorized') is True
        and gate.get('automatic_extension') is False):
        raise RuntimeError('Fresh exact PRE, delivered remarks and positive ROOT gate required')
    fixed=[me,ce,ple,he];boundaries=[pe,se,be,pbe,re,ge]
    if NEW_BUDGET_PATH.exists():
        newbudget,nbe=stage_budget()
        if newbudget['packet_sha256']!=pe['sha256']:raise RuntimeError('New budget binds reviewed packet')
        boundaries.append(nbe)
    elif stage!='pilot' or not allow_STOP:raise RuntimeError('Reviewed first pilot must anchor new budget')
    if stage=='diagnostic':
        resource,rse=file_snapshot(CACHE/'pilot'/'neutral-resource-packet.json',gate.get('resource_packet_sha256'))
        if (resource.get('status')!='TIMING_ONLY_COMPLETE_STOP' or resource.get('quality_read_or_routed') is not False
            or gate.get('comparison_count') not in range(1,len(scope['comparisons'])+1)
            or gate.get('endpoint_names')!=list(dict.fromkeys(n for p in scope['comparisons'][:gate['comparison_count']] for n in (p['control'],p['candidate'])))):
            raise RuntimeError('Actual timing resource gate and exact comparison prefix required')
        fixed.append(rse)
    if NEW_BUDGET_PATH.exists() and time.time()>=science_end():raise TimeoutError('New scientific budget exhausted')
    stop=CACHE/'STOP'
    if stop.exists():
        if not allow_STOP or digest(stop)!=gate.get('prior_STOP_sha256'):raise RuntimeError('Active new-stage cancellation')
    else:
        archive=stage_dir(stage)/'prior-STOP'
        if not archive.exists() or digest(archive)!=gate.get('prior_STOP_sha256'):raise RuntimeError('Owned STOP archive required')
    return dict(packet,_scope=scope,_manifest=manifest,_boundary_entries=boundaries,
        _fixed_entries=fixed,_packet_sha=pe['sha256'],_helper_bytes=helper,_gate=gate)

def require_continuation_gate(stage,allow_STOP=False):
    """Fresh exact continuation PRE; prior checkpoint acceptance is lineage only."""
    if stage!='diagnostic':raise RuntimeError('Continuation permits diagnostic only')
    directory=stage_dir(stage);packet,pe=file_snapshot(directory/'neutral-method-PRE-packet.json')
    b,be=stage_budget()
    scope,se=file_snapshot(directory/'scope.json',packet['scope_sha256'])
    manifest,me=file_snapshot(directory/'stage-manifest.json',packet['stage_manifest_sha256'])
    checks,ce=file_snapshot(directory/'CPU-checks.json',packet['CPU_checks_sha256'])
    resource,rse=file_snapshot(directory/'resource-forecast.json',packet['resource_forecast_sha256'])
    baselines,bse=file_snapshot(directory/'baseline-reuse.json',packet['baseline_reuse_sha256'])
    helper,he=file_snapshot(JOB_SOURCE,packet['job_source_sha256'],False)
    original,oe=file_snapshot(ACCEPTED_CACHE/'neutral-pre-packet.json',packet['original_packet_sha256'])
    review,re=file_snapshot(directory/'fresh-method-PRE-review.json')
    gate,ge=file_snapshot(directory/'root-run-gate.json')
    admission,ae=file_snapshot(directory/'root-resource-gate.json')
    from research.phase_sparse_experiment import diagnostic_scope,diagnostic_forecast,verify_baseline_reuse
    if (scope!=diagnostic_scope() or packet.get('attempt_id')!='plan03' or packet.get('allowed_stages')!=['diagnostic']
        or packet.get('code_hashes')!=code_hashes() or packet.get('current_budget_sha256')!=be['sha256']
        or be['sha256']!=CONTINUATION_BUDGET_SHA or b['packet_sha256']!=oe['sha256']
        or digest(FREEZE)!=FREEZE_SHA or packet.get('input_freeze_sha256')!=FREEZE_SHA
        or [digest(p) for p in DEPENDENCIES]!=EXPECTED_DEPENDENCIES
        or checks.get('source_code_hashes')!=code_hashes() or checks.get('errors') or checks.get('failures')
        or packet.get('no_reanchor') is not True or packet.get('automatic_extension') is not False
        or resource.get('forecast_is_proved_bound') is not False):
        raise RuntimeError('Exact continuation source/input/budget/CPU/resource lineage required')
    # This verification hashes retained probabilities/checkpoints; it never infers or rescores baselines.
    verify_baseline_reuse(baselines)
    if not (review.get('packet_sha256')==pe['sha256'] and review.get('model')=='GPT-6.1 Sol'
        and review.get('history')=='fork_none' and review.get('verdict') in ('APPROVE_WITH_LIMITS','APPROVE')
        and review.get('allowed_stages')==['diagnostic'] and review.get('source_code_hashes')==code_hashes()
        and gate.get('approved') is True and gate.get('stage')=='diagnostic' and gate.get('attempt_id')=='plan03'
        and gate.get('packet_sha256')==pe['sha256'] and gate.get('fresh_review_sha256')==re['sha256']
        and gate.get('remarks_delivered_to_user') is True and gate.get('current_budget_sha256')==be['sha256']
        and gate.get('no_reanchor') is True and gate.get('automatic_extension') is False
        and gate.get('comparison_count')==len(scope['comparisons']) and gate.get('endpoint_names')==scope['endpoint_names']
        and gate.get('useful_signal_pause') is False):
        raise RuntimeError('New exact continuation PRE and positive ROOT gate required')
    if not (admission.get('approved') is True and admission.get('packet_sha256')==pe['sha256']
        and admission.get('scope_sha256')==se['sha256'] and admission.get('current_budget_sha256')==be['sha256']
        and admission.get('resource_forecast_sha256')==rse['sha256'] and admission.get('baseline_reuse_sha256')==bse['sha256']
        and admission.get('endpoint_names')==scope['endpoint_names'] and admission.get('comparison_count')==len(scope['comparisons'])
        and admission.get('final_reserve_seconds')==3600):
        raise RuntimeError('Separate exact positive continuation resource gate required')
    remaining=b['scientific_end_unix']-time.time()
    if remaining<=0:raise TimeoutError('Original anchored scientific cutoff exhausted')
    if allow_STOP:
        if (directory/'launch-claim.json').exists() or list((CACHE/'fits').glob('diagnostic-plan03-*')):
            raise RuntimeError('No continuation replay')
        if remaining<diagnostic_forecast(scope['endpoint_names'],None)['projected_seconds']:
            raise TimeoutError('Frozen continuation ceiling no longer resource admitted')
    stop=CACHE/'STOP';archive=directory/'prior-STOP'
    if stop.exists():
        if not allow_STOP or digest(stop)!=gate.get('prior_STOP_sha256'):raise RuntimeError('Active continuation STOP')
    elif not archive.exists() or digest(archive)!=gate.get('prior_STOP_sha256'):
        raise RuntimeError('Owned continuation STOP archive required')
    return dict(packet,_scope=scope,_manifest=manifest,_boundary_entries=[pe,be,oe,se,re,ge,ae],
        _fixed_entries=[me,ce,rse,bse,he],_packet_sha=pe['sha256'],_helper_bytes=helper,_gate=gate,
        _original_started_unix=b['started_unix'])

def require_diagnostic_gate(stage,allow_STOP=False):
    """New fixed proposal and fresh METHOD PRE; pilot approvals confer no authority."""
    if stage!='diagnostic':raise RuntimeError('Diagnostic plan permits diagnostic only')
    directory=stage_dir(stage);packet,pe=file_snapshot(directory/'neutral-method-PRE-packet.json')
    b,be=stage_budget();original,oe=file_snapshot(CACHE/'neutral-pre-packet.json',packet['original_packet_sha256'])
    scope,se=file_snapshot(directory/'scope.json',packet['scope_sha256'])
    manifest,me=file_snapshot(directory/'stage-manifest.json',packet['stage_manifest_sha256'])
    checks,ce=file_snapshot(directory/'CPU-checks.json',packet['CPU_checks_sha256'])
    _,le=file_snapshot(directory/'resource-lifecycle-evidence.json',packet['lifecycle_evidence_sha256'])
    _,cpe=file_snapshot(CACHE/'CPU-profile.json',packet['CPU_profile_sha256'])
    _,ote=file_snapshot(ANCESTOR_CACHE/'recovery/attempt02/pilot-receipt.json',packet['ancestor_timing_receipt_sha256'])
    helper,he=file_snapshot(JOB_SOURCE,packet['job_source_sha256'],False)
    resource,rse=file_snapshot(CACHE/'pilot/neutral-resource-packet.json',packet['resource_packet_sha256'])
    actual_post,ape=file_snapshot(CACHE/'pilot/recovery01/neutral-actual-POST-packet.json',packet['actual_POST_packet_sha256'])
    post,poe=file_snapshot(directory/'root-pilot-POST-acceptance.json',packet['ROOT_timing_acceptance_sha256'])
    _,spe=file_snapshot(directory/'ROOT-actual-POST-spawn-attestation.json',packet['ROOT_POST_spawn_attestation_sha256'])
    review,re=file_snapshot(directory/'fresh-method-PRE-review.json')
    gate,ge=file_snapshot(directory/'root-run-gate.json')
    admission,ae=file_snapshot(directory/'root-resource-gate.json')
    from research.phase_sparse_experiment import diagnostic_scope,diagnostic_forecast
    if (scope!=diagnostic_scope() or packet.get('attempt_id')!=attempt_id() or packet.get('allowed_stages')!=['diagnostic']
        or packet.get('code_hashes')!=code_hashes() or packet.get('current_budget_sha256')!=be['sha256']
        or b['packet_sha256']!=oe['sha256'] or digest(FREEZE)!=FREEZE_SHA
        or packet.get('input_freeze_sha256')!=FREEZE_SHA or [digest(p) for p in DEPENDENCIES]!=EXPECTED_DEPENDENCIES
        or checks.get('source_code_hashes')!=code_hashes() or checks.get('errors') or checks.get('failures')
        or resource.get('status')!='TIMING_ONLY_COMPLETE_STOP' or resource.get('quality_read_or_routed') is not False
        or actual_post.get('resource_packet_sha256')!=rse['sha256']
        or packet.get('no_reanchor') is not True or packet.get('automatic_extension') is not False):
        raise RuntimeError('Exact diagnostic method/source/budget/resource/CPU lineage required')
    if not (post.get('accepted') is True and post.get('resource_packet_sha256')==rse['sha256']
        and post.get('actual_POST_packet_sha256')==packet.get('actual_POST_packet_sha256')
        and post.get('fresh_different_reviewer') is True and post.get('remarks_delivered_to_user') is True):
        raise RuntimeError('Separate accepted fresh actual timing POST required')
    if not (review.get('packet_sha256')==pe['sha256'] and review.get('model')=='GPT-6.1 Sol'
        and review.get('history')=='fork_none' and review.get('verdict') in ('APPROVE_WITH_LIMITS','APPROVE')
        and review.get('allowed_stages')==['diagnostic'] and review.get('source_code_hashes')==code_hashes()
        and gate.get('approved') is True and gate.get('stage')=='diagnostic' and gate.get('attempt_id')==attempt_id()
        and gate.get('packet_sha256')==pe['sha256'] and gate.get('fresh_review_sha256')==re['sha256']
        and gate.get('pilot_POST_acceptance_sha256')==poe['sha256'] and gate.get('remarks_delivered_to_user') is True
        and gate.get('current_budget_sha256')==be['sha256'] and gate.get('no_reanchor') is True
        and gate.get('automatic_extension') is False and gate.get('comparison_count')==6
        and gate.get('endpoint_names')==scope['endpoint_names']):
        raise RuntimeError('New exact METHOD PRE and positive ROOT diagnostic gate required')
    if not (admission.get('approved') is True and admission.get('packet_sha256')==pe['sha256']
        and admission.get('current_budget_sha256')==be['sha256'] and admission.get('resource_packet_sha256')==rse['sha256']
        and admission.get('scope_sha256')==se['sha256'] and admission.get('comparison_count')==6
        and admission.get('endpoint_names')==scope['endpoint_names'] and admission.get('final_reserve_seconds')==3600):
        raise RuntimeError('Separate exact positive diagnostic resource gate required')
    remaining=b['scientific_end_unix']-time.time()
    if remaining<=0:raise TimeoutError('Original anchored scientific cutoff exhausted')
    if allow_STOP:
        if (directory/'launch-claim.json').exists() or list((CACHE/'fits').glob('diagnostic-'+attempt_id()+'-*')):
            raise RuntimeError('No diagnostic replay or old endpoint reuse')
        if remaining<diagnostic_forecast(scope['endpoint_names'],resource)['projected_seconds']:
            raise TimeoutError('Whole proposed ceiling no longer resource admitted')
    stop=CACHE/'STOP'
    if stop.exists():
        if not allow_STOP or digest(stop)!=gate.get('prior_STOP_sha256'):raise RuntimeError('Active diagnostic STOP')
    elif not (directory/'prior-STOP').exists() or digest(directory/'prior-STOP')!=gate.get('prior_STOP_sha256'):
        raise RuntimeError('Owned diagnostic STOP archive required')
    return dict(packet,_scope=scope,_manifest=manifest,_boundary_entries=[pe,be,oe,se,poe,re,ge,ae],
        _fixed_entries=[me,ce,he,rse,ape,le,cpe,ote,spe],_packet_sha=pe['sha256'],_helper_bytes=helper,_gate=gate,
        _original_started_unix=b['started_unix'])

def require_recovery_gate(stage,allow_STOP=False):
    """One new owned timing attempt, same original pilot cutoff and budget bytes."""
    if stage!='pilot':raise RuntimeError('Recovery cannot authorize diagnostic/raw statistics')
    directory=stage_dir(stage);packet,pe=file_snapshot(directory/'technical-packet.json')
    b,be=stage_budget();oldclaim,oc=file_snapshot(CACHE/'pilot/launch-claim.json',packet['original_claim_sha256'])
    oldsupervisor,ose=file_snapshot(CACHE/'pilot/supervisor.json',packet['original_supervisor_sha256'])
    original,op=file_snapshot(CACHE/'neutral-pre-packet.json',packet['original_packet_sha256'])
    manifest,me=file_snapshot(directory/'stage-manifest.json',packet['stage_manifest_sha256'])
    scope,se=file_snapshot(CACHE/'scope.json',original['scope_sha256'])
    native,ne=file_snapshot(CACHE/'ownership-recovery01/native-CPU-checks.json',packet['native_CPU_checks_sha256'])
    regression,rege=file_snapshot(CACHE/'ownership-recovery01/regression-CPU-checks.json',packet['regression_CPU_checks_sha256'])
    recovery_checks,rce=file_snapshot(CACHE/'ownership-recovery01/recovery-CPU-checks.json',packet['recovery_CPU_checks_sha256'])
    review,re=file_snapshot(directory/'fresh-lifecycle-review.json')
    gate,ge=file_snapshot(directory/'root-run-gate.json')
    helper,he=file_snapshot(JOB_SOURCE,original['job_source_sha256'],False)
    from research.phase_sparse_experiment import validate_scope,PILOT_NAMES
    validate_scope(scope)
    cutoff=oldclaim['started_unix']+PILOT_SECONDS
    if (packet.get('attempt_id')!='recovery01' or packet.get('allowed_stages')!=['pilot']
        or packet.get('code_hashes')!=code_hashes() or [digest(p) for p in DEPENDENCIES]!=EXPECTED_DEPENDENCIES
        or any(packet['code_hashes'].get(str(p.relative_to(ROOT)))!=original['code_hashes'].get(str(p.relative_to(ROOT))) for p in CODE[:3])
        or packet.get('current_budget_sha256')!=be['sha256'] or b['packet_sha256']!=op['sha256']
        or oldclaim['packet_sha256']!=op['sha256'] or oldclaim['started_unix']!=b['started_unix']
        or packet.get('original_pilot_deadline_unix')!=cutoff or cutoff!=oldsupervisor['hard_deadline_unix']
        or oldsupervisor.get('cleanup_complete') is not True or oldsupervisor.get('returncode')!=1
        or digest(FREEZE)!=FREEZE_SHA or packet.get('pilot_names')!=list(PILOT_NAMES)
        or packet.get('epochs_per_fit')!=2 or packet.get('automatic_extension') is not False
        or native.get('errors') or native.get('failures') or regression.get('errors') or regression.get('failures')
        or native.get('source_code_hashes')!=code_hashes() or regression.get('source_code_hashes')!=code_hashes()):
        raise RuntimeError('Exact failed-attempt/source/budget/CPU recovery lineage required')
    if recovery_checks.get('errors') or recovery_checks.get('failures') or recovery_checks.get('source_code_hashes')!=code_hashes():
        raise RuntimeError('Exact passing recovery contract checks required')
    if not (review.get('packet_sha256')==pe['sha256'] and review.get('model')=='GPT-6.1 Sol'
        and review.get('history')=='fork_none' and str(review.get('verdict','')).startswith(('READY','PASS','APPROVE'))
        and review.get('allowed_stages')==['pilot'] and gate.get('approved') is True
        and gate.get('packet_sha256')==pe['sha256'] and gate.get('fresh_review_sha256')==re['sha256']
        and gate.get('remarks_delivered_to_user') is True and gate.get('current_budget_sha256')==be['sha256']
        and gate.get('attempt_id')=='recovery01' and gate.get('original_pilot_deadline_unix')==cutoff
        and gate.get('no_reanchor') is True and gate.get('automatic_extension') is False):
        raise RuntimeError('Fresh focused lifecycle review and exact ROOT recovery gate required')
    deadline=min(b['scientific_end_unix'],cutoff)
    if time.time()>=deadline:raise TimeoutError('Original pilot deadline exhausted; no extension')
    stop=CACHE/'STOP'
    if stop.exists():
        if not allow_STOP or digest(stop)!=gate.get('prior_STOP_sha256'):raise RuntimeError('Active recovery STOP')
    else:
        archive=directory/'prior-STOP'
        if not archive.exists() or digest(archive)!=gate.get('prior_STOP_sha256'):raise RuntimeError('Owned recovery STOP archive required')
    if list((CACHE/'fits').glob('*')):raise RuntimeError('Recovery allowed only after zero-fit initial failure')
    return dict(packet,_scope=scope,_manifest=manifest,_boundary_entries=[pe,be,oc,ose,op,se,re,ge],
        _fixed_entries=[me,ne,rege,rce,he],_packet_sha=pe['sha256'],_helper_bytes=helper,_gate=gate,
        _original_started_unix=oldclaim['started_unix'])

def activate_once(stage,ownership):
    packet=require_gate(stage,allow_STOP=True);directory=stage_dir(stage);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'launch-claim.json').open('x',encoding='utf-8') as f:
        ownership['claim_owned']=True
        activation=time.time();started=packet.get('_original_started_unix',activation)
        f.write(json.dumps(dict(stage=stage,packet_sha256=packet['_packet_sha'],started_unix=started,activation_unix=activation))+'\n')
    try:
        archive=directory/'prior-STOP'
        if archive.exists():raise RuntimeError('No stage replay')
        (CACHE/'STOP').rename(archive);ownership['STOP_moved']=True
        if digest(archive)!=packet['_gate']['prior_STOP_sha256']:raise RuntimeError('STOP changed before atomic move')
        if (CACHE/'STOP').exists():raise RuntimeError('New cancellation after atomic move')
        if stage=='pilot' and not recovery_active():anchor_budget(started,packet)
    except BaseException:
        restore_STOP(stage,ownership,'Activation failed');raise
    packet['_stage_started']=started
    return packet
def restore_STOP(stage,ownership,reason):
    if not ownership.get('claim_owned'):return
    archive=stage_dir(stage)/'prior-STOP'
    data=archive.read_bytes() if ownership.get('STOP_moved') and archive.exists() else (reason+'\n').encode()
    try:
        with (CACHE/'STOP').open('xb') as f:f.write(data)
    except FileExistsError:pass

class RuntimeGuard:
    """Entry/end hashes; per-case ordinary stat mutation and per-allocation cancellation.

    Exact timestamp restoration is outside the lightweight stat threat model.
    Stage end hashes invalidate changed bytes before scientific acceptance.
    """
    def __init__(self,entries,deadline):
        self.entries={};self.deadline=deadline
        for e in entries:
            p=str(Path(e['path']).resolve());key=os.path.normcase(p);e=dict(e,path=p)
            if key in self.entries and self.entries[key]!=e:raise RuntimeError('Conflicting duplicate boundary')
            self.entries[key]=e
        self.verify_bytes()
    def check_time(self):
        if (CACHE/'STOP').exists():raise RuntimeError('Explicit STOP')
        if time.time()>=self.deadline:raise TimeoutError('Hard cutoff; final reserve retained')
        for e in getattr(self,'runtime_boundaries',[]):
            if stamp(e['path'])!=e['stamp']:raise RuntimeError('Validated runtime boundary mutated')
    def check(self,paths=()):
        self.check_time()
        for path in list(paths)+CODE+DEPENDENCIES+[FREEZE]:
            key=os.path.normcase(str(Path(path).resolve()))
            if key not in self.entries or stamp(key)!=self.entries[key]['stamp']:raise RuntimeError('Input/code stat mutation')
    def verify_bytes(self):
        for e in self.entries.values():
            self.check_time()
            if stamp(e['path'])!=e['stamp'] or digest(e['path'])!=e['sha256']:raise RuntimeError('Immutable stage byte mutation')
    def allocation(self,device,estimated_bytes=0):
        self.check_time()
        if str(device).startswith('cuda'):
            import torch
            free,_=torch.cuda.mem_get_info(device)
            if free<GPU_RESERVE_BYTES+estimated_bytes:raise RuntimeError('Live2500MiB GPU reserve/admission')
            return int(free)
    def require_protected(self):
        if getattr(self,'protected_stage',None) not in ('pilot','diagnostic') or os.environ.get('PHASE_SPARSE_SUPERVISED')!=getattr(self,'packet_sha',None):
            raise RuntimeError('Protected owned worker required')
        self.check()

def require_worker(stage):
    p=require_gate(stage)
    if os.environ.get('PHASE_SPARSE_SUPERVISED')!=p['_packet_sha']:raise RuntimeError('Owned worker binding')
    claim,_=file_snapshot(stage_dir(stage)/'launch-claim.json')
    if claim['stage']!=stage or claim['packet_sha256']!=p['_packet_sha']:raise RuntimeError('Exact owned claim')
    bind_worker_identity(stage,p['_packet_sha'])
    if not worker_owned(stage):raise RuntimeError('Only supervisor own child may write stage receipts')
    _,identity_entry=file_snapshot(stage_dir(stage)/'worker-ownership.json')
    deadline=min(science_end(),claim['started_unix']+PILOT_SECONDS) if stage=='pilot' else science_end()
    guard=RuntimeGuard(p['_manifest']['files']+p['_boundary_entries']+p['_fixed_entries']+[identity_entry],deadline)
    guard.runtime_boundaries=p['_boundary_entries']+[identity_entry];guard.protected_stage=stage;guard.packet_sha=p['_packet_sha']
    guard.approved_comparison_count=p['_gate'].get('comparison_count',0)
    guard.require_protected();return guard

def worker_owned(stage):
    """Exact worker PID, privately attested native Job membership and lineage."""
    try:
        receipt=read(stage_dir(stage)/'supervisor.json')
        identity=read(stage_dir(stage)/'worker-ownership.json')
        return (identity.get('actual_worker_pid')==os.getpid()
            and identity.get('created_process_pid')==receipt.get('child_pid')
            and identity.get('packet_sha256')==receipt.get('packet_sha256')==os.environ.get('PHASE_SPARSE_SUPERVISED')
            and identity.get('member_of_exact_private_Job') is True and identity.get('owned_lineage_verified') is True
            and receipt.get('stage')==stage and receipt.get('created_suspended') is True
            and receipt.get('child_assigned_before_resume') is True and receipt.get('child_membership_verified') is True)
    except (OSError,ValueError,RuntimeError):return False

def bind_worker_identity(stage,packet_sha):
    """Wait for supervisor to verify this interpreter inside its private Job.

    Windows venv python.exe may bootstrap a distinct interpreter PID. Merely
    accepting its claimed parent PID would weaken ownership; only the supervisor
    can query membership against its non-inherited anonymous Job handle.
    """
    directory=stage_dir(stage);request=directory/f'worker-identity-request-{os.getpid()}.json'
    with request.open('x',encoding='utf-8') as f:
        f.write(json.dumps(dict(actual_worker_pid=os.getpid(),claimed_parent_pid=os.getppid(),packet_sha256=packet_sha))+'\n')
    claim=read(directory/'launch-claim.json')
    deadline=min(science_end(),claim['started_unix']+PILOT_SECONDS) if stage=='pilot' else science_end()
    until=min(deadline,time.time()+15)
    while not worker_owned(stage):
        if (CACHE/'STOP').exists():raise RuntimeError('Cancellation before owned worker binding')
        if time.time()>=until:raise TimeoutError('Exact private Job/worker binding not established')
        time.sleep(.01)

def verify_job_worker(job,created_process,request,packet_sha):
    """Native membership plus actual direct bootstrap lineage; no PID substitution."""
    pid=request.get('actual_worker_pid')
    if not isinstance(pid,int) or pid<=0 or request.get('packet_sha256')!=packet_sha:
        raise RuntimeError('Invalid worker identity request')
    if created_process.poll() is not None:raise RuntimeError('Owned bootstrap already exited')
    c,w,k=job.c,job.w,job.kernel
    k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];k.OpenProcess.restype=w.HANDLE
    k.Process32FirstW.argtypes=[w.HANDLE,w.LPVOID];k.Process32FirstW.restype=w.BOOL
    k.Process32NextW.argtypes=[w.HANDLE,w.LPVOID];k.Process32NextW.restype=w.BOOL
    class ProcessEntry(c.Structure):
        _fields_=[('size',w.DWORD),('usage',w.DWORD),('pid',w.DWORD),('heap',c.c_size_t),
            ('module',w.DWORD),('threads',w.DWORD),('parent',w.DWORD),('priority',w.LONG),('flags',w.DWORD),('exe',w.WCHAR*260)]
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:raise c.WinError(c.get_last_error())
    try:
        member=w.BOOL()
        if not k.IsProcessInJob(handle,job.handle,c.byref(member)) or not member.value:
            raise RuntimeError('Requesting PID is not in this exact owned private Job')
        snapshot=k.CreateToolhelp32Snapshot(2,0)
        if snapshot==c.c_void_p(-1).value:raise c.WinError(c.get_last_error())
        try:
            row=ProcessEntry();row.size=c.sizeof(row);found=k.Process32FirstW(snapshot,c.byref(row));parent=None
            while found:
                if row.pid==pid:parent=int(row.parent);break
                found=k.Process32NextW(snapshot,c.byref(row))
            if parent is None or (pid!=created_process.pid and parent!=created_process.pid):
                raise RuntimeError('Actual worker is not direct owned process or verified venv-bootstrap child')
        finally:
            if not k.CloseHandle(snapshot):raise c.WinError(c.get_last_error())
    finally:
        if not k.CloseHandle(handle):raise c.WinError(c.get_last_error())
    return dict(actual_worker_pid=pid,actual_parent_pid=parent,created_process_pid=created_process.pid,
        packet_sha256=packet_sha,member_of_exact_private_Job=True,owned_lineage_verified=True,
        lineage_kind='direct_created_process' if pid==created_process.pid else 'venv_bootstrap_direct_child',verified_unix=time.time())

def attest_pending_worker(job,created_process,stage,packet_sha):
    directory=stage_dir(stage)
    if (directory/'worker-ownership.json').exists():return
    for path in directory.glob('worker-identity-request-*.json'):
        reject=directory/(path.stem+'-rejected.json')
        if reject.exists():continue
        try:
            request=read(path);identity=verify_job_worker(job,created_process,request,packet_sha)
            save(directory/'worker-ownership.json',identity);return
        except (OSError,ValueError,RuntimeError) as error:
            # An unrelated request cannot cancel or bind the actual worker.
            save(reject,dict(status='FOREIGN_OR_INVALID_PID_REJECTED',error=str(error),packet_sha256=packet_sha))

def load_job(helper_bytes):
    # Execute the exact hash-validated byte snapshot, not a second loader read.
    module=types.ModuleType('phase_sparse_native_job');module.__file__=str(JOB_SOURCE)
    sys.modules[module.__name__]=module
    exec(compile(helper_bytes,str(JOB_SOURCE),'exec'),module.__dict__)
    return module
def owned_job(module,stop,deadline):
    """Native membership before resume, with both subdeadline and science cutoff."""
    class StopAwareJob(module.WindowsTrainingJob):
        def assign_and_resume(self,process):
            native_resume=self.kernel.ResumeThread;native_close=self.kernel.CloseHandle
            def resume(thread):
                if Path(stop).exists():raise RuntimeError('Cancellation before native resume')
                if time.time()>=deadline:raise TimeoutError('Hard cutoff before native resume')
                return native_resume(thread)
            def close(handle):
                result=native_close(handle)
                if not result:raise self.c.WinError(self.c.get_last_error())
                return result
            self.kernel.ResumeThread=resume;self.kernel.CloseHandle=close
            try:return super().assign_and_resume(process)
            finally:self.kernel.ResumeThread=native_resume;self.kernel.CloseHandle=native_close
        def close(self):
            if self.handle:
                if not self.kernel.CloseHandle(self.handle):raise self.c.WinError(self.c.get_last_error())
                self.handle=None
    return StopAwareJob()
def cleanup_owned(job,child,receipt,path,write):
    errors=[]
    if child is not None:
        try:
            if child.poll() is None:
                try:
                    if job is not None:job.terminate()
                finally:
                    if child.poll() is None:child.kill()
            child.wait(timeout=30)
        except BaseException as e:errors.append(str(e))
    if job is not None:
        try:job.close()
        except BaseException as e:errors.append(str(e))
    receipt.update(cleanup_complete=not errors and (child is None or child.poll() is not None),cleanup_errors=errors)
    if write:save(path,receipt)
    if errors and write:record_stop('Owned cleanup incomplete')

def supervised(stage,device):
    directory=stage_dir(stage);ownership=dict(claim_owned=False,STOP_moved=False)
    job=child=None;receipt=dict(stage=stage,status='preflight',scientific_post_review_accepted=False,fresh_POST_required=True)
    try:
        p=require_gate(stage,allow_STOP=True);module=load_job(p['_helper_bytes'])
        p=activate_once(stage,ownership)
        deadline=min(science_end(),p['_stage_started']+PILOT_SECONDS) if stage=='pilot' else science_end()
        if stage=='diagnostic':
            from research.phase_sparse_experiment import admission_forecast,diagnostic_forecast
            resource=read(RESOURCE_CACHE/'pilot'/'neutral-resource-packet.json')
            forecast=(diagnostic_forecast if diagnostic_plan_active() else admission_forecast)(p['_scope']['comparisons'][0]['pending_new_fits'],resource)
            if deadline-time.time()<forecast['projected_seconds']:raise TimeoutError('First complete comparison and tail not admitted')
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free<2500:raise RuntimeError('Live prelaunch GPU reserve')
        job=owned_job(module,CACHE/'STOP',deadline)
        env=os.environ.copy();env['PYTHONUTF8']='1';env['PHASE_SPARSE_SUPERVISED']=p['_packet_sha']
        with (directory/'worker.log').open('x',encoding='utf-8') as log:
            child=subprocess.Popen([sys.executable,'-m','research.phase_sparse_experiment','_worker','--stage',stage,'--device',device],cwd=ROOT,env=env,
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            receipt.update(child_pid=child.pid,status='suspended',created_suspended=True,prelaunch_GPU_free_MiB=free,
                hard_deadline_unix=deadline,budget_sha256=ORIGINAL_BUDGET_SHA,packet_sha256=p['_packet_sha'])
            save(directory/'supervisor.json',receipt)
            if (CACHE/'STOP').exists() or time.time()>=deadline:raise RuntimeError('Cancellation/cutoff before native resume')
            receipt.update(job.assign_and_resume(child),status='running');save(directory/'supervisor.json',receipt)
            while child.poll() is None:
                if (CACHE/'STOP').exists() or time.time()>=deadline:record_stop('External STOP/hard cutoff');job.terminate();break
                attest_pending_worker(job,child,stage,p['_packet_sha'])
                time.sleep(.1)
            child.wait(timeout=30);receipt.update(status='exited',returncode=child.returncode)
            record_stop('Timing/diagnostic stage ended; separate next-stage decision required')
    except BaseException as e:
        receipt.update(status='error',error_type=type(e).__name__,error=str(e))
        if ownership['claim_owned']:restore_STOP(stage,ownership,str(e))
        else:save(CACHE/('preflight-error-'+uuid.uuid4().hex+'.json'),receipt)
        raise
    finally:cleanup_owned(job,child,receipt,directory/'supervisor.json',ownership['claim_owned'])
    return receipt
