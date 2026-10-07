"""Readonly inherited budget, source/proposal seals and exact adaptive gates."""
from pathlib import Path
import hashlib
import json
import time
import os
from research.token_windows__support import read, digest, snapshot as initial_snapshot, cache_dir, FREEZE, FREEZE_SHA

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.runtime/token-windows-adaptive-v1'
STUDY=ROOT/'experiments/token-windows-adaptive-v1'
INITIAL_ROOT=Path('C:/Users/urako/.codex/worktrees/token-window-study/AIMO-Interpretability-Challenge-2026')
INITIAL_CACHE=INITIAL_ROOT/'.runtime/token-windows-v1'
BUDGET_SHA='25a8b24a534cc540d429c96ae94cdb57a35d957e2ca9b130574dd140b70bc57b'
MARKER_SHA='154fb512f851dd9a81b7b90734e59bb7f938c7c686144f45396617d878447d4a'
START=1791313683.5123684
END=1791356883.5123684
FINAL_RESERVE_SECONDS=3600
GPU_RESERVE_BYTES=2500*1024**2
JOB_SOURCE=Path('C:/Dev/AIMO-geometry-gru-study/research/geometry_gru_support.py')
JOB_SHA='0df28a59c7d3d6bd6c999f6d40e9d54619cda35b3c66685150124e72e50ba6b3'
CODE=[ROOT/'research'/('token_windows_adaptive_'+x+'.py') for x in ('features','predictor','experiment','_support')]
CODE += [ROOT/'research/token_windows_candidate_config.py']


def save(path,value):
    path=Path(path).resolve()
    if not (path.is_relative_to(CACHE.resolve()) or path.is_relative_to(STUDY.resolve())):
        raise RuntimeError('Adaptive stage must never write initial/foreign artifacts')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def object_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def code_hashes():
    return {str(p.relative_to(ROOT)):digest(p) for p in CODE}


def budget():
    if digest(INITIAL_CACHE/'budget.json')!=BUDGET_SHA or digest(INITIAL_CACHE/'budget-anchor-sha256.txt')!=MARKER_SHA:
        raise RuntimeError('Original budget/anchor mutated')
    value=read(INITIAL_CACHE/'budget.json')
    if value['started_unix']!=START or value['absolute_deadline_unix']!=END or value['budget_seconds']!=43200 or value['final_reserve_seconds']!=3600:
        raise RuntimeError('Original immutable budget mismatch; no new anchor allowed')
    return value


def check_time():
    if (CACHE/'STOP').exists() or (INITIAL_CACHE/'STOP').exists():
        raise RuntimeError('Human/legacy STOP; terminate only owned stage')
    value=budget()
    if time.time()>=END-FINAL_RESERVE_SECONDS:
        raise TimeoutError('Original scientific deadline reached')
    packet_path=CACHE/'neutral-pre-review-packet.json'
    if packet_path.exists():
        p=read(packet_path)
        if p['code_hashes']!=code_hashes() or p['frozen_hypotheses_sha256']!=digest(CACHE/'frozen-hypotheses.json'):
            raise RuntimeError('Adaptive source/config mutation')
        if p['planned_new_fits_sha256']!=digest(CACHE/'planned-new-fits.json'):
            raise RuntimeError('Exact planned fit scope mutated')
        if p['review_seal_sha256']!=digest(CACHE/'review-seal.json'):
            raise RuntimeError('Review seal mutated')
        for entry in read(CACHE/'review-seal.json')['files']:
            if digest(entry['path'])!=entry['sha256']:
                raise RuntimeError('Copied proposal/review/input mutated')
        if (CACHE/'frozen-winners.json').exists():
            if not (CACHE/'winner-sha256.txt').exists() or digest(CACHE/'frozen-winners.json')!=(CACHE/'winner-sha256.txt').read_text(encoding='ascii').strip():
                raise RuntimeError('Allfold winner freeze mutated/incomplete')
    return value


def verify_initial_seal():
    seal=read(CACHE/'initial-readonly-seal.json')
    for entry in seal['files']:
        if digest(entry['path'])!=entry['sha256']:
            raise RuntimeError('Initial accepted artifact mutated')
    if digest(FREEZE)!=FREEZE_SHA:
        raise RuntimeError('Frozen input changed')
    return seal


def snapshot():
    verify_initial_seal()
    return initial_snapshot()


def verify_case_cache(row):
    expected=read(CACHE/'cache-sha-index.json')[row['case_id']]
    directory=cache_dir(row)
    for file,key in (('output.npy','output_sha256'),('meta.json','meta_sha256')):
        if digest(directory/file)!=expected[key]:
            raise RuntimeError('Initial output/meta cache mutated')


def scope_forecast():
    times=read(CACHE/'timing-only-source.json')
    plans=read(CACHE/'frozen-hypotheses.json')
    changed=[p for p in plans['folds'] if p['action']=='NEW_CONCEPTUAL_CONFIG']
    if len(changed)!=1 or changed[0]['outer_fold']!=6:
        raise RuntimeError('Only exact frozen fold06 candidate is in scope')
    masses=times['planned_training_case_counts']
    if len(masses)!=4:
        raise RuntimeError('Exact3inner+atmost1refit ceiling required')
    return dict(maximum_new_inner_fits=3,maximum_new_outer_refits=1,maximum_new_fits=4,max_epochs=160,
        planned_training_case_counts=masses,
        empirical_max_median_seconds=sum(masses)*160*times['max_median_epoch_seconds_per_case']*1.5+600,
        conservative_scientific_seconds=sum(masses)*160*times['max_epoch_seconds_per_case']*1.5+600,
        uncertainty_multiplier=1.5,setup_reserve_seconds=600,
        hidden8_speed_discount_used=False,refit_upper_bound='160 only for admission; actual epoch/LR must be own-inner-derived',
        original_deadline_unix=END,final_reserve_seconds=FINAL_RESERVE_SECONDS)


def require_resource_gate(now=None):
    check_time()
    p=read(CACHE/'neutral-pre-review-packet.json')
    gate=read(CACHE/'root-resource-gate.json')
    forecast=scope_forecast()
    remaining=END-FINAL_RESERVE_SECONDS-(time.time() if now is None else now)
    if (gate.get('approved') is not True or gate.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
        or gate.get('budget_sha256')!=BUDGET_SHA or gate.get('maximum_new_fits')!=4
        or p['resource_forecast_sha256']!=digest(CACHE/'resource-forecast.json')
        or p['timing_only_source_sha256']!=digest(CACHE/'timing-only-source.json')
        or read(CACHE/'resource-forecast.json')['forecast']!=forecast
        or forecast['conservative_scientific_seconds']>remaining):
        raise RuntimeError('Current-now inherited-budget resource admission rejected')
    return dict(admitted=True,current_remaining_scientific_seconds=remaining,forecast=forecast,checked_unix=time.time())


def require_gate():
    check_time()
    p=read(CACHE/'neutral-pre-review-packet.json')
    gate=read(CACHE/'root-run-gate.json')
    review=read(CACHE/'independent-pre-review-receipt.json')
    if (gate.get('approved') is not True or gate.get('stage')!='adaptive'
        or gate.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
        or gate.get('fresh_review_sha256')!=digest(CACHE/'independent-pre-review-receipt.json')
        or not gate.get('user_remarks_delivered') or gate.get('maximum_new_fits')!=4
        or review.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
        or not str(review.get('verdict','')).startswith(('READY','APPROVE','PASS'))
        or review.get('history')!='fork_none' or review.get('model')!='GPT-6.1 Sol'
        or p['initial_readonly_seal_sha256']!=digest(CACHE/'initial-readonly-seal.json')
        or p['cache_sha_index_sha256']!=digest(CACHE/'cache-sha-index.json')
        or p['method_plan_sha256']!=digest(STUDY/'PLAN_RU.md')
        or p['cpu_checks_sha256']!=digest(CACHE/'CPU-checks.json')
        or read(CACHE/'CPU-checks.json')['source_code_hashes']!=p['code_hashes']
        or read(CACHE/'CPU-checks.json')['failures']!=0 or read(CACHE/'CPU-checks.json')['errors']!=0
        or p['input_freeze_sha256']!=digest(FREEZE) or digest(JOB_SOURCE)!=JOB_SHA):
        raise RuntimeError('NEW exact method PRE, user remarks and ROOT gate required')
    verify_initial_seal()
    return p


def require_worker():
    require_gate()
    if os.environ.get('TOKEN_WINDOW_ADAPTIVE_SUPERVISED')!=digest(CACHE/'neutral-pre-review-packet.json'):
        raise RuntimeError('Fits/new inference require protected owned worker')
