"""Private IO and exact review/budget/resource gates for one new series."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import time
import math

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '4')
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.runtime/token-windows-v1'
STUDY = ROOT / 'experiments/token-windows-v1'
SOURCE = Path('C:/Dev/AIMO-Interpretability-Challenge-2026/data/eos-corpus')
PRIOR_CACHE = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v1/cases')
FREEZE = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
FREEZE_SHA = 'ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
BUDGET_SECONDS = 43200
FINAL_RESERVE_SECONDS = 3600
GPU_RESERVE_BYTES = 2500 * 1024**2
PILOT_SECONDS = 1800
CODE = [ROOT / 'research' / ('token_windows_' + name + '.py')
        for name in ('features', 'predictor', 'experiment', '_support')]

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def code_hashes():
    return {str(p.relative_to(ROOT)): digest(p) for p in CODE}

def snapshot():
    if digest(FREEZE) != FREEZE_SHA:
        raise ValueError('Frozen input SHA changed')
    d = read(FREEZE)
    families = set(d['family_labels'])
    assert len(d['rows']) == 426 and len(families) == 72 and len(d['folds']) == 10
    assert len({r['case_id'] for r in d['rows']}) == 426
    assert sorted(f for s in d['folds'] for f in s['test']) == sorted(families)
    for s in d['folds']:
        a, b, c = (set(s[k]) for k in ('train', 'validation', 'test'))
        assert not a & b and not a & c and not b & c and a | b | c == families
    for r in d['rows']:
        assert int(r['historical_robust'] == 'True') == d['family_labels'][r['family_id']]
    return d

def require_gate(stage):
    p = read(CACHE / 'neutral-pre-review-packet.json')
    g = read(CACHE / 'root-run-gate.json')
    plan_path = STUDY / ('REVISION_RU.md' if p.get('scientific_revision') else 'PLAN_RU.md')
    if (g.get('approved') is not True or stage not in g.get('allowed_stages', [])
            or g.get('packet_sha256') != digest(CACHE / 'neutral-pre-review-packet.json')
            or not g.get('fresh_sol_review') or not g.get('remarks_delivered_to_user')
            or not g.get('new_12h_budget_authorized') or p['code_hashes'] != code_hashes()
            or g.get('technical_delta_receipt_sha256') != p.get('technical_delta_receipt_sha256')
            or p.get('technical_delta_receipt_sha256') != digest(CACHE / 'technical-delta-receipt.json')
            or p.get('prior_PRE_receipt_sha256') != digest(CACHE / 'independent-pre-review-receipt.json')
            or p['input_freeze_sha256'] != digest(FREEZE)
            or p['preparation_receipt_sha256'] != digest(CACHE / 'preparation-receipt.json')
            or p['plan_sha256'] != digest(plan_path)):
        raise RuntimeError('Matching new independent PRE, user remarks and root gate required')
    if (CACHE / 'STOP').exists():
        raise RuntimeError('Explicit STOP')
    if p.get('scientific_revision'):
        review_path = CACHE / 'independent-revision-pre-review-receipt.json'
        review = read(review_path)
        verdict = str(review.get('verdict', ''))
        if (g.get('fresh_sol_review') != digest(review_path)
                or review.get('packet_sha256') != digest(CACHE / 'neutral-pre-review-packet.json')
                or not (verdict.startswith('READY') or verdict in ('PASS','APPROVE'))):
            raise RuntimeError('Fresh exact scientific revision PRE required; old PRE is insufficient')
    return p

def budget():
    d = read(CACHE / 'budget.json')
    if digest(CACHE / 'budget.json') != (CACHE / 'budget-anchor-sha256.txt').read_text(encoding='ascii').strip():
        raise RuntimeError('Immutable new-series budget bytes changed')
    assert d['budget_seconds'] == BUDGET_SECONDS
    assert d['final_reserve_seconds'] == FINAL_RESERVE_SECONDS
    assert d['absolute_deadline_unix'] - d['started_unix'] == BUDGET_SECONDS
    packet = read(CACHE / 'neutral-pre-review-packet.json')
    assert d['packet_sha256'] == packet.get('budget_anchor_packet_sha256', digest(CACHE / 'neutral-pre-review-packet.json'))
    if packet.get('scientific_revision') and packet.get('immutable_budget_sha256') != digest(CACHE / 'budget.json'):
        raise RuntimeError('Revision does not bind exact original immutable budget')
    return d

def check_time():
    if (CACHE / 'STOP').exists():
        raise RuntimeError('STOP received during scientific work')
    d = budget()
    if time.time() >= d['absolute_deadline_unix'] - FINAL_RESERVE_SECONDS:
        raise TimeoutError('Scientific work exhausted new budget; final reserve preserved')
    return d

def recompute_forecast(pilot):
    expected = {'length_metadata', 'output_whole', 'output_windows_128'}
    records = pilot.get('records', [])
    if (pilot.get('status') != 'timing_only_complete' or pilot.get('scientific_fits') != 3
            or not pilot.get('predictions_discarded') or len(records) != 3
            or {r['name'] for r in records} != expected):
        raise RuntimeError('Pilot receipt is incomplete or not timing-only')
    costs = {}
    for r in records:
        seconds = r.get('seconds', 0)
        if r.get('epochs') != 2 or not isinstance(seconds, (float, int)) or not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError('Invalid actual pilot timing/epoch count')
        free = r.get('minimum_observed_cuda_free_bytes')
        if free is not None and free < GPU_RESERVE_BYTES:
            raise RuntimeError('Pilot did not preserve GPU reserve')
        costs[r['name']] = seconds / 2
    return 40 * 160 * 1.5 * (costs['length_metadata'] + costs['output_whole'] + 3 * costs['output_windows_128'])

def scope_forecast(configs):
    """Resource-only forecast; original pilot plus actual frozen train-case counts."""
    from research.token_windows_experiment import inner_splits
    pilot = read(CACHE / 'pilot-receipt.json')
    recompute_forecast(pilot)  # Validate all immutable actual pilot timing records.
    costs = {r['name']:r['seconds']/2 for r in pilot['records']}
    d = snapshot()
    pilot_train, _ = inner_splits(d, d['folds'][0])[0]
    pilot_cases = len(rows_for(d, pilot_train))
    ratios = []
    for outer in d['folds']:
        ratios.extend(max(1.,len(rows_for(d,tr))/pilot_cases) for tr,_ in inner_splits(d,outer))
        ratios.append(max(1.,len(rows_for(d,outer['train']+outer['validation']))/pilot_cases))
    names = [c['name'] for c in configs]
    allowed = {'length_metadata','output_windows_8','output_windows_32','output_windows_128'}
    if not names or len(names)!=len(set(names)) or not set(names)<=allowed:
        raise RuntimeError('Excluded whole endpoint or invalid revision scope')
    seconds = sum(costs['length_metadata'] if n=='length_metadata' else costs['output_windows_128'] for n in names)
    return dict(candidate_names=names, projected_scientific_seconds=sum(ratios)*160*1.5*seconds,
        maximum_fits=len(names)*40, maximum_epochs=160, pilot_train_cases=pilot_cases,
        sum_fit_train_case_ratios=sum(ratios), minimum_fit_ratio=min(ratios),maximum_fit_ratio=max(ratios),
        uncertainty_multiplier=1.5, source='actual first pilot; windows32/8 conservatively use windows128 time',
        policy='All30 inner plus10 refit fits per endpoint; actual train-case ratio perfit; all160epochs')

def require_resource_gate(now=None):
    require_gate('study')
    g = read(CACHE / 'root-resource-gate.json')
    b = budget()
    pilot = read(CACHE / 'pilot-receipt.json')
    packet = read(CACHE / 'neutral-pre-review-packet.json')
    if packet.get('scientific_revision'):
        from research.token_windows_experiment import CANDIDATES
        forecast_path = CACHE / 'revision-resource-forecast.json'
        forecast = read(forecast_path)
        projected = scope_forecast(CANDIDATES)['projected_scientific_seconds']
        maximum_fits = 80
        current_packet_sha = digest(CACHE / 'neutral-pre-review-packet.json')
    else:
        forecast_path = CACHE / 'resource-forecast.json'
        forecast = read(forecast_path)
        projected = recompute_forecast(pilot)
        maximum_fits = 200
        current_packet_sha = b['packet_sha256']
    current = time.time() if now is None else now
    remaining = b['absolute_deadline_unix'] - current - FINAL_RESERVE_SECONDS
    admitted = not (g.get('approved') is not True or g.get('packet_sha256') != current_packet_sha
            or g.get('pilot_sha256') != digest(CACHE / 'pilot-receipt.json')
            or g.get('forecast_sha256') != digest(forecast_path)
            or g.get('absolute_deadline_unix') != b['absolute_deadline_unix']
            or pilot.get('absolute_deadline_unix') != b['absolute_deadline_unix']
            or forecast.get('absolute_deadline_unix') != b['absolute_deadline_unix']
            or forecast.get('packet_sha256') != current_packet_sha
            or forecast.get('pilot_sha256') != g['pilot_sha256']
            or forecast.get('maximum_remaining_fits') != maximum_fits
            or forecast.get('fits_within_remaining_budget') is not True
            or not math.isclose(forecast.get('conservative_projected_scientific_seconds', -1), projected, rel_tol=1e-12)
            or projected > remaining or remaining <= 0)
    save(CACHE / 'resource-admission-receipt.json', dict(admitted=admitted,
        checked_unix=current, current_scientific_seconds_remaining=remaining,
        independently_recomputed_scientific_seconds=projected,
        absolute_deadline_unix=b['absolute_deadline_unix'], final_reserve_seconds=FINAL_RESERVE_SECONDS,
        packet_sha256=current_packet_sha, pilot_sha256=digest(CACHE / 'pilot-receipt.json'),
        forecast_sha256=digest(forecast_path)))
    if not admitted:
        raise RuntimeError('Actual pilot and current resource admission required')
    check_time()

def rows_for(d, ids):
    ids = set(ids)
    return [r for r in d['rows'] if r['family_id'] in ids]

def cache_dir(row):
    return PRIOR_CACHE / row['case_id'].replace(':', '__')
