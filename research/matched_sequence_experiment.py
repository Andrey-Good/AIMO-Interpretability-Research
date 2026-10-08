"""CPU prepare -> fresh PRE -> protected pilot -> reviewed whole-fold admission.

Outer held families remain absent from every fit and selection. The cohort has
already been examined; these are matched exploratory OOF comparisons.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
# The scientific supervisor path stays stdlib-only until its immutable anchor.
# Torch/NumPy imports and all worker startup then consume the scientific clock.
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('pilot', 'full', 'recovery'):
    from research.matched_sequence__support import supervised as launch_owned_stage
    launch_parser = argparse.ArgumentParser()
    launch_parser.add_argument('command', choices=['pilot', 'full', 'recovery'])
    launch_parser.add_argument('--device', default='cuda')
    launch_args = launch_parser.parse_args()
    launch_result = launch_owned_stage(launch_args.command, launch_args.device)
    sys.exit(1 if launch_args.command == 'recovery' and launch_result.get('failed') else 0)

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from research.matched_sequence__support import (
    ROOT, CACHE, STUDY, SOURCE, FREEZE, FREEZE_SHA, ACCEPTED, OLD, JOB_SOURCE, CODE,
    BUDGET_SECONDS, FINAL_RESERVE_SECONDS, PILOT_SECONDS, read, save, digest, object_sha,
    stamp, boundary, code_hashes, snapshot, rows_for, require_worker, supervised, budget, record_stop, validate_scope, META_KINDS)
from research.matched_sequence_features import (
    arrays, partitions, check_coverage, Scale, ordered_sequence, pooled_statistics, position_bin)
from research.matched_sequence_predictor import (
    FirstHead, SecondHead, frozen, fit_first, predict_views, derive_schedule, scores,
    fit_second, predict_second_protocol, mass_for, paired_family_ci, validate_meta_inputs)

MEMO = {}
VIEW_MEMO = {}
REUSE_INDEX = {}
EXPORTED = {}
RECOVERY_ROOT = CACHE/'recovery-02'


def configs():
    fixed = dict(projection=32, hidden=16, lr=.001, wd=.1, patience=8)
    items = [dict(name='phase_pair01_p32', source='phase', phases=[0, 1, 2], phase_groups=[[0, 1], [2]], **fixed),
             dict(name='phase_q_matched_p32', source='phase', phases=[0], phase_groups=[[0]], **fixed)]
    for k in (1, 2, 4):
        items.append(dict(name=f'sparse_k{k}_p32', source='sparse', k=k, mode='interleaved', **fixed))
    # Hypothesis controls are optional resource priorities, never an implicit grid.
    for source, groups, k, name in [('phase', [[0, 1, 2]], None, 'phase_all_lr0003'),
                                   ('phase', [[0, 1], [2]], None, 'phase_pair01_lr0003'),
                                   ('sparse', None, None, 'sparse_all_lr0003'),
                                   ('sparse', None, 4, 'sparse_k4_lr0003')]:
        c = dict(fixed, name=name, source=source, lr=.0003)
        c.update(dict(phases=[0, 1, 2], phase_groups=groups) if source == 'phase' else dict(k=k, mode='whole' if k is None else 'interleaved'))
        items.append(c)
    for name in ('phase_pair01_p32', 'sparse_k1_p32'):
        original = next(c for c in items if c['name'] == name)
        items.append(dict(original, name=name+'_patience24', patience=24))
    return items


def config(name):
    return next(c for c in configs() if c['name'] == name)


def family_splits(rows):
    labels = {r['family_id']: int(r['historical_robust'] == 'True') for r in rows}
    ids = sorted(labels); y = [labels[f] for f in ids]
    if min(Counter(y).values()) < 3:
        raise ValueError('Insufficient train-only families for three grouped splits')
    return [([r for r in rows if r['family_id'] in {ids[int(i)] for i in a}],
             [r for r in rows if r['family_id'] in {ids[int(i)] for i in b}])
            for a, b in StratifiedKFold(3, shuffle=True, random_state=1042).split(ids, y)]




def validate_fit(train, validation, c, context, guard, pilot):
    d = snapshot(); outer = d['folds'][context['outer_fold']-1]
    allowed = set(outer['train']+outer['validation'])
    if not ({r['family_id'] for r in train+validation} <= allowed):
        raise ValueError('Outer test family entered fit or selection')
    if c not in configs():
        raise ValueError('Candidate settings changed without new review')
    if pilot:
        if guard.protected_stage != 'pilot' or c['name'] not in guard.scope['names']:
            raise ValueError('Timing-only stage/config boundary')
        a, _ = family_splits(rows_for(d, allowed))[0]
        if [r['case_id'] for r in train] != [r['case_id'] for r in a] or validation:
            raise ValueError('Timing pilot exact first frozen inner train and no quality selection')
    elif guard.protected_stage not in ('full', 'recovery'):
        raise ValueError('Full-stage native worker required')
    else:
        permitted = set(guard.scope['base_all10']) | {m['source'] for m in guard.scope.get('meta', [])}
        if c['name'] not in permitted:
            raise ValueError('Candidate outside post-pilot frozen scope')
    if guard.protected_stage == 'recovery':
        import os
        unit = os.environ.get('MATCHED_SEQUENCE_UNIT', '')
        if unit.startswith('outer'):
            if context['outer_fold'] != int(unit[5:]) or c['name'] != 'phase_pair01_p32':
                raise ValueError('First fit outside exact recovery whole fold')
        elif unit != 'meta' or c['name'] != 'sparse_k1_p32':
            raise ValueError('No first fitting in position/aggregate units')
    if set(context.get('excluded_families', [])) & {r['family_id'] for r in train+validation}:
        raise ValueError('Held meta/crossfit family entered first-head checkpoint selection')


def first_cached(train, validation, c, device, guard, context, seed, schedule=None):
    guard.require_protected()
    identity = dict(train=[r['case_id'] for r in train], validation=[r['case_id'] for r in validation],
                    config=c, seed=seed, fixed_schedule=schedule)
    key = object_sha(identity)
    if key in MEMO:
        return MEMO[key]
    if key in REUSE_INDEX:
        item = REUSE_INDEX[key]
        if item['identity'] != json.loads(json.dumps(identity)):
            raise ValueError('Exact completed fit reuse identity changed')
        for part in ('receipt', 'checkpoint'):
            if digest(item[part]['path']) != item[part]['sha256']:
                raise ValueError('Exact reuse artifact changed')
        receipt = read(item['receipt']['path'])
        if receipt['status'] != 'complete':
            raise ValueError('Failed/interrupted fit cannot be reused')
        payload = torch.load(item['checkpoint']['path'], map_location='cpu', weights_only=False)
        if payload['receipt'] != receipt:
            raise ValueError('Completed checkpoint/receipt differs')
        scale = Scale(); vars(scale).update(payload['scale'])
        model = frozen(FirstHead(len(scale.mean), c)); model.load_state_dict(payload['state'])
        result = model, scale, receipt, item['provenance']
    else:
        # Failed attempts remain immutable; restart a full fit with its original seed.
        previous = CACHE/'fits'/key/'receipt.json'
        name = key
        if previous.exists():
            if read(previous)['status'] != 'failed' or guard.protected_stage != 'recovery':
                raise RuntimeError('Existing unapproved fit cannot be replayed')
            name = object_sha(dict(identity=identity, recovery='recovery-02', previous_failed_sha256=digest(previous)))
            context = dict(context, fresh_restart_of_failed_attempt=str(previous), RNG_resume=False)
        result = fit_first(train, validation, c, device, guard, name, context, seed, fixed_schedule=schedule)
    MEMO[key] = result
    return result


def cached_views(model, scale, rows, c, device, guard, name, role, provenance):
    """Disk cache retains identity/hash only; meta kinds share exact frozen outputs."""
    guard.require_protected()
    identity = dict(config=c, case_ids=[r['case_id'] for r in rows], provenance=provenance)
    key = object_sha(identity); target = CACHE/'view-cache'/f'{key}.json'
    if key not in EXPORTED:
        reused = [a for fit in REUSE_INDEX.values() for a in fit['cached_views'] if a['identity'] == identity]
        if reused:
            if len(reused) != 1 or digest(target) != reused[0]['cache']['sha256']:
                raise RuntimeError('Approved frozen probability cache changed')
            EXPORTED[key] = reused[0]['cache']['sha256']
        else:
            if target.exists():
                raise RuntimeError('Unapproved existing frozen cache; no silent inference replay')
            value = predict_views(model, scale, rows, c, device, guard, name, 'frozen_cache', provenance)
            save(target, dict(identity=identity, records=value)); EXPORTED[key] = digest(target)
            del value
    if digest(target) != EXPORTED[key]:
        raise RuntimeError('Shared frozen cache changed')
    data = read(target)
    if data['identity'] != identity:
        raise RuntimeError('Frozen cache identity changed')
    result = data['records']
    for record in result:
        record['split_role'] = role; record['probability_cache_sha256'] = EXPORTED[key]
    return result


def copy_records(value):
    return json.loads(json.dumps(value, allow_nan=False))


def release_models():
    # No model/scaler/view graph survives a whole unit; hashes remain on disk.
    for model, scale, receipt, provenance in MEMO.values():
        model.to('cpu')
    MEMO.clear(); VIEW_MEMO.clear()
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def selected_first(train, c, outer_fold, excluded, device, guard):
    """Only training families choose first-head epoch/LR; external labels absent."""
    receipts = []
    for j, (a, b) in enumerate(family_splits(train), 1):
        ctx = dict(outer_fold=outer_fold, purpose='own_training_first_selection', inner_fold=j, excluded_families=excluded)
        model, scale, receipt, provenance = first_cached(a, b, c, device, guard, ctx, 1142+outer_fold+100*(j-1))
        receipts.append(receipt); model.to('cpu')
    schedule = derive_schedule(receipts)
    ctx = dict(outer_fold=outer_fold, purpose='first_full_training_refit', excluded_families=excluded,
               schedule_selected_from_training_only=[r['name'] for r in receipts])
    model, scale, receipt, provenance = first_cached(train, [], c, device, guard, ctx, 3142+outer_fold, schedule)
    model.to(device); return model, scale, receipt, provenance


def annotate(records, receipt, fold_id):
    for record in records:
        record['first_fitted_families'] = receipt['fitted_families']
        record['outer_fold'] = fold_id
    return records


def second_inputs(train, validation, c, protocol, outer_fold, device, guard, tag):
    """Crossfit validation/test always follows all three fold heads then averages."""
    excluded = sorted({r['family_id'] for r in validation})
    train_records = []; validation_batches = []
    if protocol == 'in_sample':
        model, scale, receipt, provenance = selected_first(train, c, outer_fold, excluded, device, guard)
        train_records = annotate(cached_views(model, scale, train, c, device, guard, receipt['name'], 'meta_train_in_sample', provenance), receipt, outer_fold)
        validation_batches = annotate(cached_views(model, scale, validation, c, device, guard, receipt['name'], 'meta_evaluation', provenance), receipt, outer_fold) if validation else []
        model.to('cpu')
    else:
        for j, (a, held) in enumerate(family_splits(train), 1):
            exclude = excluded+sorted({r['family_id'] for r in held})
            model, scale, receipt, provenance = selected_first(a, c, outer_fold, exclude, device, guard)
            held_records = annotate(cached_views(model, scale, held, c, device, guard, receipt['name'], 'meta_train_family_OOF', provenance), receipt, outer_fold)
            for record in held_records:
                record['first_crossfit_fold'] = j
            train_records.extend(held_records)
            validation_batches.append(annotate(cached_views(model, scale, validation, c, device, guard, receipt['name'], 'meta_evaluation_foldhead', provenance), receipt, outer_fold) if validation else [])
            model.to('cpu')
        by_id = {r['case_id']: r for r in train_records}; train_records = [by_id[r['case_id']] for r in train]
    validate_meta_inputs(train, train_records, validation, validation_batches, protocol)
    save(CACHE/'sequences'/f'{tag}.json', dict(protocol=protocol, train=train_records,
                                             evaluation=validation_batches, outer_fold=outer_fold))
    if c['source'] == 'sparse':
        position_summary(train_records, snapshot(), tag+'-training')
        for i, batch in enumerate(validation_batches if protocol == 'crossfit' else [validation_batches]):
            if batch:
                position_summary(batch, snapshot(), tag+f'-evaluation-head{i+1}')
    return train_records, validation_batches


def admit_whole_unit(guard, plan, completed_folds):
    """Routing uses elapsed time and frozen timing/counts, never predictions."""
    guard.check_time()
    remaining = guard.deadline-time.time()
    admitted = plan['forecast_seconds'] <= remaining
    save(CACHE/'full/admission'/f'{plan["name"]}.json', dict(
        admitted=admitted, completed_outer_folds=list(completed_folds),
        forecast_seconds=plan['forecast_seconds'], remaining_work_seconds=remaining,
        work_cutoff_unix=guard.deadline, resource_only=True, quality_access=False))
    return admitted


def base_all10(c, d, device, guard, resource):
    """Complete each numeric outer fold before considering the next whole fold."""
    all_records = []; completed = []
    if [s['fold'] for s in d['folds']] != list(range(1, 11)):
        raise ValueError('Outer traversal order changed')
    for outer in d['folds']:
        if not admit_whole_unit(guard, resource['fold_plans'][outer['fold']-1], completed):
            break
        train = rows_for(d, outer['train']+outer['validation']); receipts = []; inner_records = []
        for j, (a, b) in enumerate(family_splits(train), 1):
            ctx = dict(outer_fold=outer['fold'], purpose='base_inner', inner_fold=j)
            model, scale, receipt, provenance = first_cached(a, b, c, device, guard, ctx, 1142+outer['fold']+100*(j-1))
            model.to(device)
            inner_records.extend(annotate(cached_views(model, scale, b, c, device, guard, receipt['name'], 'base_inner_validation', provenance), receipt, outer['fold']))
            receipts.append(receipt); model.to('cpu')
        selection = dict(outer_fold=outer['fold'], schedule=derive_schedule(receipts), receipt_names=[r['name'] for r in receipts])
        save(CACHE/'selection'/f'{c["name"]}-outer{outer["fold"]}.json', dict(inner_predictions=inner_records, selection=selection))
        train = rows_for(d, outer['train']+outer['validation']); test = rows_for(d, outer['test'])
        ctx = dict(outer_fold=outer['fold'], purpose='base_outer_refit', excluded_families=outer['test'])
        model, scale, receipt, provenance = first_cached(train, [], c, device, guard, ctx, 3142+outer['fold'], selection['schedule'])
        model.to(device)
        records = annotate(cached_views(model, scale, test, c, device, guard, receipt['name'], 'sealed_outer', provenance), receipt, outer['fold'])
        validate_completed_records(d, records, [outer['fold']])
        save(CACHE/'sealed'/f'{c["name"]}-outer{outer["fold"]}.json', records)
        all_records.extend(records); completed.append(outer['fold']); model.to('cpu')
        save(CACHE/'full/completed-coverage.json', dict(completed_outer_folds=completed,
            cases=len(all_records), complete72familyOOF=len(completed) == 10,
            quality_metrics_computed=False, private_predictions=True))
        release_models()
    return all_records, completed


def validate_completed_records(d, records, completed):
    if completed != list(range(1, len(completed)+1)):
        # A single fold is allowed for validation before appending to the prefix.
        if len(completed) != 1 or completed[0] not in range(1, 11):
            raise ValueError('Completed fold order/duplicates')
    expected = {r['case_id']: s['fold'] for s in d['folds'] if s['fold'] in completed
                for r in rows_for(d, s['test'])}
    if len(records) != len(expected) or len({r['case_id'] for r in records}) != len(records):
        raise ValueError('Completed case coverage/duplicates')
    if {r['case_id']: r['outer_fold'] for r in records} != expected:
        raise ValueError('Completed outer fold prediction alignment')


def meta_series(item, d, device, guard):
    c = config(item['source']); protocol = item['protocol']; selections = []; prepared = {}
    outer_folds = d['folds'] if item['coverage'] == 'all10_outer' else d['folds'][:1]
    for outer in outer_folds:
        full_train = rows_for(d, outer['train']+outer['validation'])
        splits = family_splits(full_train) if item['coverage'] == 'all10_outer' else family_splits(full_train)[:1]
        traces = {kind: [] for kind in item['kinds']}
        for j, (a, b) in enumerate(splits, 1):
            tag = f'{c["name"]}-{protocol}-outer{outer["fold"]}-inner{j}'
            tr, va = second_inputs(a, b, c, protocol, outer['fold'], device, guard, tag)
            for kind in item['kinds']:
                model, receipt = fit_second(a, tr, b, va, kind, protocol, device, guard, tag+'-'+kind, 5142+outer['fold']+100*(j-1))
                p = predict_second_protocol(model, va, kind, protocol, device, guard)
                save(CACHE/'meta-inner'/f'{tag}-{kind}.json', dict(case_ids=[r['case_id'] for r in b], probabilities=p.tolist(), metrics=scores(b, p)[0], receipt=receipt))
                traces[kind].append(receipt)
            if item['coverage'] == 'examined_inner22':
                prepared[item['source']+'-'+protocol] = dict(coverage='examined_inner22', kinds=item['kinds'], outer_fold=1, inner_fold=1,
                    limitation='Previously examined 22-family validation; meta checkpoint-selected here, no new confirmatory claim')
        selections.append(dict(outer_fold=outer['fold'], traces=traces))
    if item['coverage'] == 'examined_inner22':
        return prepared
    save(CACHE/'selection'/f'{c["name"]}-{protocol}-meta-all10-freeze.json', selections)
    result = {kind: [] for kind in item['kinds']}
    for outer, selection in zip(outer_folds, selections):
        train = rows_for(d, outer['train']+outer['validation']); test = rows_for(d, outer['test'])
        tag = f'{c["name"]}-{protocol}-outer{outer["fold"]}-refit'
        tr, va = second_inputs(train, test, c, protocol, outer['fold'], device, guard, tag)
        for kind in item['kinds']:
            schedule = derive_schedule(selection['traces'][kind]) if kind.startswith('gru') else None
            # Test families never reach fit_second, even as a validation argument.
            empty_eval = [[], [], []] if protocol == 'crossfit' else []
            model, receipt = fit_second(train, tr, [], empty_eval, kind, protocol, device, guard, tag+'-'+kind, 7142+outer['fold'], fixed_schedule=schedule)
            p = predict_second_protocol(model, va, kind, protocol, device, guard)
            records = [dict(case_id=r['case_id'], family_id=r['family_id'], label=int(r['historical_robust'] == 'True'),
                            probability=float(v), outer_fold=outer['fold'], meta_kind=kind, protocol=protocol) for r, v in zip(test, p)]
            save(CACHE/'sealed'/f'{tag}-{kind}.json', records); result[kind].extend(records)
    release_models(); return result


def archive_bindings(d):
    """Validate exact saved lineage without fitting, inference or rescoring."""
    base = OLD/'.runtime/phase-summary-study-v1'; target = base/'sealed-outer/phase_0_h'
    selection = read(target/'selection-freeze.json'); old_oof = read(target/'private-predictions.json')
    if len(selection) != 10 or len(old_oof) != 426:
        raise ValueError('Historical all10 endpoint incomplete')
    rows = {r['case_id']: r for r in d['rows']}; files = [boundary(target/n) for n in ('selection-freeze.json', 'private-predictions.json', 'receipt.json')]
    trained_sources = {}; first = None
    for outer, selected in zip(d['folds'], selection):
        if outer['fold'] != selected['fold']:
            raise ValueError('Historical outer fold alignment')
        inner = family_splits(rows_for(d, outer['train']+outer['validation']))
        for j, (a, b) in enumerate(inner):
            folder = base/'fits'/selected['record']['attempt_ids'][j]; receipt = read(folder/'receipt.json'); identity = receipt['identity']
            if (receipt['status'] != 'completed' or identity['input_freeze_sha256'] != FREEZE_SHA
                    or identity['train_case_ids'] != [r['case_id'] for r in a]
                    or identity['validation_case_ids'] != [r['case_id'] for r in b]
                    or receipt['diagnostics'] != selected['record']['diagnostics'][j]):
                raise ValueError('Historical exact fit/population/epoch history mismatch')
            for relative, sha in identity['code_hashes'].items():
                actual = base/'fixed-frozen-source'/relative
                if not actual.exists() or digest(actual) != sha:
                    raise ValueError('Actual historical trained-source snapshot mismatch: '+str(actual))
                trained_sources[str(actual)] = sha
            files += [boundary(folder/n) for n in ('receipt.json', 'best.pt', 'transform.npz')]
            saved = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
            scaler = np.load(folder/'transform.npz')
            if saved['selected_epoch'] != receipt['diagnostics']['best_epoch'] or saved['config'] != identity['config']:
                raise ValueError('Historical chosen checkpoint/config mismatch')
            if any(not np.isfinite(scaler[k]).all() for k in ('mean', 'scale', 'cov_mean', 'cov_scale')):
                raise ValueError('Historical scaler nonfinite')
            if outer['fold'] == 1 and j == 0:
                retained = [r for r in selected['record']['inner_oof'] if r['inner_fold'] == 1]
                if [r['probability'] for r in retained] != receipt['probabilities']:
                    raise ValueError('Historical reverse22 retained probabilities mismatch')
                first = dict(seed=identity['seed'], best_epoch=saved['selected_epoch'], epochs=receipt['diagnostics']['epochs'],
                             train_cases=len(a), train_families=len({r['family_id'] for r in a}), validation_cases=len(b), validation_families=len({r['family_id'] for r in b}),
                             stored_metrics=receipt['diagnostics']['history'][saved['selected_epoch']-1]['inner_validation_metrics'],
                             receipt=str(folder/'receipt.json'), checkpoint=str(folder/'best.pt'), scaler=str(folder/'transform.npz'),
                             selected_probability_source=str(target/'selection-freeze.json'), epoch_LR_history=receipt['diagnostics']['history'])
        expected_test = set(outer['test'])
        fold_records = [r for r in old_oof if r['outer_fold'] == outer['fold']]
        if {r['family_id'] for r in fold_records} != expected_test:
            raise ValueError('Historical test fold mismatch')
        attempts = {r['attempt_id'] for r in fold_records}
        if len(attempts) != 1:
            raise ValueError('Historical outer endpoint has multiple unbound checkpoints')
        folder = base/'fits'/next(iter(attempts)); receipt = read(folder/'receipt.json'); identity = receipt['identity']
        full_train = rows_for(d, outer['train']+outer['validation'])
        if (receipt['status'] != 'completed' or identity['train_case_ids'] != [r['case_id'] for r in full_train]
                or identity['validation_case_ids'] or identity['target_epochs'] != selected['record']['refit_epochs']
                or identity['refit_schedule'] != selected['record']['refit_lr_schedule']
                or identity['input_freeze_sha256'] != FREEZE_SHA):
            raise ValueError('Historical actual outer refit population/frozen epoch/LR mismatch')
        saved = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
        scaler = np.load(folder/'transform.npz')
        if saved['config'] != identity['config'] or saved['selected_epoch'] != identity['target_epochs']:
            raise ValueError('Historical outer checkpoint mismatch')
        if receipt['diagnostics']['fitted_families'] != sorted({r['family_id'] for r in full_train}):
            raise ValueError('Historical outer scaler fitted-family mismatch')
        if any(not np.isfinite(scaler[k]).all() for k in ('mean', 'scale', 'cov_mean', 'cov_scale')):
            raise ValueError('Historical outer scaler nonfinite')
        for relative, sha in identity['code_hashes'].items():
            actual = base/'fixed-frozen-source'/relative
            if digest(actual) != sha:
                raise ValueError('Historical actual outer trained source mismatch')
        files += [boundary(folder/n) for n in ('receipt.json', 'best.pt', 'transform.npz')]
    for record in old_oof:
        row = rows[record['case_id']]
        if record['family_id'] != row['family_id'] or record['label'] != int(row['historical_robust'] == 'True'):
            raise ValueError('Historical frozen label alignment')
    if len({r['case_id'] for r in old_oof}) != 426:
        raise ValueError('Historical OOF duplicate/missing cases')
    files += [boundary(path) for path in trained_sources]
    metrics_path = OLD/'experiments/phase-summary-study-v1/full_metrics.csv'
    with metrics_path.open(newline='', encoding='utf-8-sig') as file:
        metric_rows = list(csv.DictReader(file))
    matching = [r for r in metric_rows if r.get('name', r.get('model', '')) == 'phase_0_h']
    save(CACHE/'historical-binding.json', dict(status='exact_retained_no_inference_no_rescore', trained_source_hashes=trained_sources,
         files=files+[boundary(metrics_path)], old_OOF_path=str(target/'private-predictions.json'), first_inner=first,
         aggregate_rows=matching, expected_family_ACC=.75, expected_correct=54, families=72,
         expected_case_correct=302, cases=426, reverse22_reuse='existing original inner_oof and fit probability arrays; no repeated scientific inference',
         old_method='Q-only mean/sample variance; actual historical head/scaler/warmup/80..400epoch/patience50/wd.01; wrappers not historical training source'))
    return files+[boundary(metrics_path)]


def retained_sparse_binding(d):
    directory = ACCEPTED/'.runtime/phase-sparse-fragments-v1/diagnostic/plan03/recovery04'
    checkpoint_path = directory/'checkpoints/diagnostic-recovery04-sparse_k1_p32.pt'
    fit_path = directory/'fits/diagnostic-recovery04-sparse_k1_p32.json'
    prediction_path = directory/'predictions-sparse_k1_p32.json'
    receipt = read(fit_path); saved_predictions = read(prediction_path)
    train, validation = family_splits(rows_for(d, d['folds'][0]['train']+d['folds'][0]['validation']))[0]
    if (receipt['status'] != 'complete' or receipt['seed'] != 1143 or receipt['best_epoch'] != 2
            or receipt['train_case_ids'] != [r['case_id'] for r in train]
            or receipt['validation_case_ids'] != [r['case_id'] for r in validation]
            or saved_predictions['case_ids'] != receipt['validation_case_ids']):
        raise ValueError('Accepted sparse checkpoint/population lineage mismatch')
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if payload['receipt'] != receipt or payload['fitted_families'] != receipt['fitted_families']:
        raise ValueError('Accepted sparse checkpoint receipt mismatch')
    model = FirstHead(49152, config('sparse_k1_p32')); model.load_state_dict(payload['state'], strict=True)
    for key in ('mean', 'std', 'coordinate_mass', 'cmean', 'cstd'):
        if not np.isfinite(payload[key]).all() or np.asarray(payload[key]).dtype != np.float64:
            raise ValueError('Accepted sparse scaler mismatch')
    packet = read(directory/'neutral-recovery-PRE-packet.json')
    lineage = packet['original_scientific_source_hashes']
    # Recovery adapter retains the actual scientific source in its private archive.
    archives = packet['entry_source_archives']
    files = [boundary(p) for p in (checkpoint_path, fit_path, prediction_path, directory/'neutral-recovery-PRE-packet.json')]
    for entry in archives:
        if isinstance(entry, dict) and 'path' in entry and Path(entry['path']).is_file():
            if entry.get('sha256') and digest(entry['path']) != entry['sha256']:
                raise ValueError('Accepted recovery source archive changed')
            files.append(boundary(entry['path']))
    value = dict(checkpoint_path=str(checkpoint_path), receipt_path=str(fit_path), predictions_path=str(prediction_path),
                 files=files, original_scientific_source_hashes=lineage, entry_source_archives=archives,
                 train_families=receipt['fitted_families'], validation_families=sorted({r['family_id'] for r in validation}),
                 old_validation_selected=True, reuse_role='exploratory positional frozen inference only; forbidden ordinary meta training checkpoint')
    save(CACHE/'retained-sparse-binding.json', value); return files


def position_summary(records, d, tag):
    """Prospective bins/roles, coverage retained; no ranking or best-bin selection."""
    row_by_id = {r['case_id']: r for r in d['rows']}; summary = {}
    for kind, strata in [('relative_bin', range(4)), ('role', sorted({int(m['role']) for r in records for v in r['views'] for m in v['metadata']}))]:
        for stratum in strata:
            covered = []; probabilities = []; positions = 0
            for record in records:
                selected = [(v['probability'], m) for v in record['views'] for m in v['metadata']
                            if (position_bin(m['relative_position']) if kind == 'relative_bin' else int(m['role'])) == stratum]
                if selected:
                    covered.append(row_by_id[record['case_id']]); probabilities.append(np.mean([p for p, m in selected])); positions += len(selected)
            summary[kind+'_'+str(stratum)] = dict(covered_cases=len(covered), covered_families=len({r['family_id'] for r in covered}),
                available_saved_positions=positions, available_cases=len(records),
                metrics=scores(covered, probabilities)[0] if covered else None)
    save(CACHE/'positions'/f'{tag}.json', dict(status='exploratory_fixed_strata', summary=summary,
         bin_boundaries=[0, .25, .5, .75, 1], no_best_bin_selection=True, source_probability_sequences_private=True,
         input_roles=sorted({r.get('split_role', 'unknown') for r in records}),
         limitation='Position subsets have different coverage; checkpoint/seed/multiplicity and selected-old-validation optimism excluded'))


def position_audit(d, device, guard):
    binding = read(CACHE/'retained-sparse-binding.json'); payload = torch.load(binding['checkpoint_path'], map_location='cpu', weights_only=False)
    c = config('sparse_k1_p32'); model = FirstHead(49152, c); model.load_state_dict(payload['state']); frozen(model); model.to(device)
    scale = Scale()
    for key in ('mean', 'std', 'coordinate_mass', 'cmean', 'cstd', 'fitted_families'):
        setattr(scale, key, payload[key])
    train, validation = family_splits(rows_for(d, d['folds'][0]['train']+d['folds'][0]['validation']))[0]
    provenance = dict(checkpoint_sha256=digest(binding['checkpoint_path']), source_binding_sha256=digest(CACHE/'retained-sparse-binding.json'),
                      validation_selected_exploratory=True, historical_original_source_hashes=binding['original_scientific_source_hashes'])
    tr = annotate(predict_views(model, scale, train, c, device, guard, 'accepted_sparseK1', 'old_train_in_sample', provenance), payload['receipt'], 1)
    va = annotate(predict_views(model, scale, validation, c, device, guard, 'accepted_sparseK1', 'old_selected_validation', provenance), payload['receipt'], 1)
    retained_p = read(binding['predictions_path'])['case_probabilities']
    if not np.allclose([r['probability'] for r in va], retained_p, rtol=0, atol=1e-5):
        raise ValueError('Frozen sparse inference failed exact retained pooled-control replication')
    save(CACHE/'positions/accepted-sparseK1-private-view-predictions.json', dict(train=tr, validation=va, binding=binding))
    position_summary(tr, d, 'accepted_sparseK1_train_in_sample'); position_summary(va, d, 'accepted_sparseK1_selected_validation')
    model.to('cpu'); release_models()


def cpu_checks(d):
    checks = {}
    for n in range(1, 65):
        for k in (1, 2, 4, 8):
            for mode in ('interleaved', 'contiguous'):
                ix = partitions(n, k, mode); check_coverage(ix, n)
                assert max(map(len, ix)) <= k
                if mode == 'interleaved':
                    m = (n+k-1)//k
                    assert all(np.array_equal(a, np.arange(j, n, m)) for j, a in enumerate(ix))
    checks['all_positions_interleave_tails'] = True
    for outer in d['folds']:
        rows = rows_for(d, outer['train']+outer['validation']); splits = family_splits(rows)
        assert sorted(r['case_id'] for a, b in splits for r in b) == sorted(r['case_id'] for r in rows)
        for a, b in splits:
            assert not {r['family_id'] for r in a} & {r['family_id'] for r in b}
            for aa, bb in family_splits(a):
                assert not {r['family_id'] for r in aa+bb} & {r['family_id'] for r in b}
        mass = mass_for(rows); assert np.isclose(sum(mass.values()), 1)
        assert all(np.isclose(sum(mass[r['case_id']] for r in rows if r['family_id'] == f), 1/len({r['family_id'] for r in rows})) for f in {r['family_id'] for r in rows})
    checks['nested_family_exclusion_and_mass'] = True
    class ToyGuard:
        def check(self, paths=()):
            pass
    toy = [dict(case_id=str(i), family_id=str(i), historical_robust=str(bool(i))) for i in range(2)]
    values = [np.array([[1e8, np.nan], [1e8+2, 3.]], dtype=np.float64), np.array([[1e8+4, 5.]], dtype=np.float64)]
    loader = lambda row, c: (values[int(row['case_id'])], [np.arange(len(values[int(row['case_id'])]))], np.zeros(8), [])
    scale = Scale().fit(toy, {}, ToyGuard(), loader)
    assert np.isclose(scale.mean[0], 1e8+2.5) and np.isclose(scale.std[0]**2, 2.75)
    assert np.isclose(scale.coordinate_mass[1], .75) and np.isclose(scale.mean[1], 13/3)
    assert np.isfinite(scale.transform(np.array([[np.nan, np.nan]]))).all()
    assert np.array_equal(scale.transform(np.array([[np.nan, np.nan]])), np.zeros((1, 2)))
    checks['central_float64_coordinate_mass_missing_clip_floor'] = True
    torch.set_num_threads(2); torch.manual_seed(7)
    first = frozen(FirstHead(3, config('phase_pair01_p32')))
    seq = [torch.tensor([[.1], [.2], [.9]]), torch.tensor([[.3]])]
    for hidden in (2, 4):
        second = SecondHead(hidden); before = {k: v.clone() for k, v in second.state_dict().items()}
        optimizer = torch.optim.AdamW(second.parameters(), lr=.01)
        output = second(seq); assert torch.allclose(output, torch.cat([second([x]) for x in seq]), atol=1e-6)
        loss = nn_bce(output, torch.tensor([1., 0.])); loss.backward(); optimizer.step()
        assert any(not torch.equal(before[k], v) for k, v in second.state_dict().items())
        assert all(p.grad is None and not p.requires_grad for p in first.parameters())
    assert np.array_equal(pooled_statistics(np.array([[.1], [.4]])), np.array([.25, .15, .1, .4, .1, .4], np.float32))
    ordered = ordered_sequence([dict(selected_ranks=[3], probability=.9), dict(selected_ranks=[0], probability=.2)])
    assert ordered.flatten().tolist() == np.array([.2, .9], np.float32).tolist()
    checks['GRU2_GRU4_packed_no_first_gradient_toy_optimization_order'] = True
    receipts = [dict(best_epoch=e, history=[dict(lr=x) for x in l]) for e, l in [(2, [.001, .0005]), (3, [.001, .001, .0005]), (1, [.001])]]
    assert derive_schedule(receipts) == (2, [.001, .001])
    checks['own_inner_epoch_LR_median_only'] = True
    # Analytic view mass and microbatch gradients: extra views never multiply a family.
    x = torch.tensor([-.2, .6, 1.1], requires_grad=True); lengths = torch.tensor([2., 1., 2.])
    mass = lengths/lengths.sum()/42
    (torch.nn.functional.binary_cross_entropy_with_logits(x, torch.ones(3), reduction='none')*mass).sum().backward()
    gradient = x.grad.clone(); x.grad = None
    for ix in ([0], [1, 2]):
        (torch.nn.functional.binary_cross_entropy_with_logits(x[ix], torch.ones(len(ix)), reduction='none')*mass[ix]).sum().backward()
    assert torch.allclose(x.grad, gradient) and np.isclose(float(mass.sum()), 1/42)
    checks['view_BCE_mass_and_microbatch_gradient_replication'] = True
    tr = [dict(case_id='t', family_id='a')]; va = [dict(case_id='v', family_id='b')]
    records = [dict(case_id='t', family_id='a', first_fitted_families=['a'])]
    validation = [dict(case_id='v', family_id='b')]
    validate_meta_inputs(tr, records, va, validation, 'in_sample')
    try:
        validate_meta_inputs(tr, records, va, [validation]*3, 'crossfit')
        raise AssertionError('Crossfit leakage accepted')
    except ValueError:
        pass
    records[0]['first_fitted_families'] = ['c']; validate_meta_inputs(tr, records, va, [validation]*3, 'crossfit')
    checks['ordinary_vs_crossfit_distinct_leakage_contract'] = True
    checks['fixed_bins_roles_no_test_position_scan'] = [position_bin(p) for p in (0, .25, .5, .75, 1)] == [0, 1, 2, 3, 3]
    class ScopeGuard:
        protected_stage = 'full'
        scope = dict(base_all10=['phase_pair01_p32'], meta=[])
    outer = d['folds'][0]; train = rows_for(d, outer['train']); validation = rows_for(d, outer['validation'])
    validate_fit(train, validation, config('phase_pair01_p32'), dict(outer_fold=1), ScopeGuard(), False)
    try:
        validate_fit(train+rows_for(d, outer['test']), validation, config('phase_pair01_p32'), dict(outer_fold=1), ScopeGuard(), False)
        raise AssertionError('Actual outer test fit accepted')
    except ValueError:
        pass
    checks['actual_frozen_outer_test_fit_gate_rejects'] = True
    checks['shared_first_fit_and_probability_cache_no_fourfold_duplication'] = dedup_cpu_proof()
    checks['native_owned_STOP_and_membership'] = native_cpu_proof()
    return checks


def whole_fold_cpu_proof(d):
    """Mock scientific operations; verify traversal and sealing without quality access."""
    names = ('first_cached', 'cached_views', 'release_models', 'save', 'scores')
    original = {n: globals()[n] for n in names}; events = []; writes = []
    class Model:
        def to(self, device):
            return self
    class SealedProbability:
        def __float__(self):
            raise AssertionError('Outer quality accessed during routing')
    class Guard:
        deadline = time.time()+60
        def check_time(self):
            pass
    resource = dict(fold_plans=[dict(name=f'outer{i}', forecast_seconds=0. if i < 3 else 1e9) for i in range(1, 11)])
    def fit(train, validation, c, device, guard, ctx, seed, schedule=None):
        events.append((ctx['outer_fold'], ctx['purpose'], ctx.get('inner_fold'), seed, schedule))
        return Model(), None, dict(name=str(len(events)), best_epoch=2, history=[dict(lr=.001)]*2,
            fitted_families=sorted({r['family_id'] for r in train})), {}
    def views(model, scale, rows, c, device, guard, name, role, provenance):
        events.append(('views', role))
        return [dict(case_id=r['case_id'], probability=SealedProbability()) for r in rows]
    def capture(path, value):
        writes.append((str(path), copy_records(value) if 'probability' not in repr(value) and 'inner_predictions' not in value else value))
    def forbidden(*args, **kwargs):
        raise AssertionError('Outer quality metric accessed during routing')
    try:
        globals().update(first_cached=fit, cached_views=views, release_models=lambda: None, save=capture, scores=forbidden)
        records, completed = base_all10(config('phase_pair01_p32'), d, 'cpu', Guard(), resource)
        assert completed == [1, 2]
        fit_events = [e for e in events if isinstance(e[0], int)]
        expected = [(i, 'base_inner', j, 1142+i+100*(j-1), None) for i in (1, 2) for j in (1, 2, 3)]
        expected.insert(3, (1, 'base_outer_refit', None, 3143, (2, [.001, .001])))
        expected.append((2, 'base_outer_refit', None, 3144, (2, [.001, .001])))
        assert fit_events == expected
        validate_completed_records(d, records, completed)
        assert not any(e[0] == 3 for e in fit_events)
        rejected = [v for p, v in writes if p.endswith('outer3.json') and '/admission/' in p.replace('\\', '/')]
        assert len(rejected) == 1 and not rejected[0]['admitted'] and not rejected[0]['quality_access']
        try:
            validate_completed_records(d, records+[records[0]], completed)
            raise AssertionError('Duplicate prediction accepted')
        except ValueError:
            pass
        events.clear(); writes.clear()
        def failing_fit(*args, **kwargs):
            ctx = args[5]
            if ctx['outer_fold'] == 2 and ctx['purpose'] == 'base_outer_refit':
                raise RuntimeError('CPU synthetic failure')
            return fit(*args, **kwargs)
        globals()['first_cached'] = failing_fit
        try:
            base_all10(config('phase_pair01_p32'), d, 'cpu', Guard(), resource)
            raise AssertionError('Failure ignored')
        except RuntimeError as error:
            assert str(error) == 'CPU synthetic failure'
        coverage = [v for p, v in writes if p.endswith('completed-coverage.json')]
        assert len(coverage) == 1 and coverage[0]['completed_outer_folds'] == [1]
        return dict(fixed_numeric_order=True, own_three_inner_then_refit_then_seal=True,
            original_seed_schedule_preserved=True, next_unaffordable_fold_not_started=True,
            partial_coverage_preserved_on_failure=True, no_outer_probability_or_metric_access=True,
            duplicate_case_rejected=True, no_actual_fit_or_inference=True)
    finally:
        globals().update(original)


def dedup_cpu_proof():
    """Toy counters verify shared fit/export identity; never call real fitting/inference."""
    import uuid
    original_fit, original_predict = globals()['fit_first'], globals()['predict_views']
    calls = dict(fit=0, inference=0); unique = uuid.uuid4().hex
    class Guard:
        def require_protected(self):
            pass
    guard = Guard(); rows = [dict(case_id='CPU_TOY_'+unique, family_id='CPU_TOY')]
    def toy_fit(*args, **kwargs):
        calls['fit'] += 1
        return None, None, {'name': 'CPU_TOY'}, {'checkpoint_sha256': unique}
    def toy_predict(*args, **kwargs):
        calls['inference'] += 1
        return [dict(case_id=rows[0]['case_id'], probability=.25, split_role='CPU_TOY')]
    try:
        globals()['fit_first'] = toy_fit; globals()['predict_views'] = toy_predict
        shared = []
        for kind in META_KINDS:
            fit = first_cached(rows, [], config('sparse_k1_p32'), 'cpu', guard, {'outer_fold': 1}, 99)
            p = cached_views(None, None, rows, config('sparse_k1_p32'), 'cpu', guard, 'CPU_TOY', kind, fit[3])
            shared.append(p[0]['probability_cache_sha256'])
        assert calls == dict(fit=1, inference=1) and len(set(shared)) == 1
        target = CACHE/'view-cache'/f'{object_sha(dict(config=config("sparse_k1_p32"), case_ids=[rows[0]["case_id"]], provenance={"checkpoint_sha256": unique}))}.json'
        before = digest(target); data = target.read_text(); target.write_text(data+' ', encoding='utf-8')
        try:
            cached_views(None, None, rows, config('sparse_k1_p32'), 'cpu', guard, 'CPU_TOY', 'test', {'checkpoint_sha256': unique})
            raise AssertionError('Shared probability cache tamper accepted')
        except RuntimeError:
            pass
        target.write_text(data, encoding='utf-8'); assert digest(target) == before
        return dict(meta_kinds=4, first_fit_calls=1, frozen_inference_calls=1, shared_probability_sha256=True, mutation_rejected=True)
    finally:
        globals()['fit_first'] = original_fit; globals()['predict_views'] = original_predict
        MEMO.clear(); VIEW_MEMO.clear()


def native_cpu_proof():
    """Real Windows processes, no corpus features/model inference or GPU startup."""
    import os
    import uuid
    from research.matched_sequence__support import load_job, owned_job, verify_job_worker, exclusive_json
    directory = CACHE/'cpu-native'/uuid.uuid4().hex; directory.mkdir(parents=True)
    module = load_job(JOB_SOURCE.read_bytes()); checks = {}
    body = "import os,json,pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(json.dumps({'actual_worker_pid':os.getpid(),'claimed_parent_pid':os.getppid(),'packet_sha256':'CPU_TOY'})); time.sleep(45)"
    def child(marker):
        return subprocess.Popen([sys.executable, '-c', body, str(marker)], cwd=ROOT,
                                creationflags=subprocess.CREATE_NO_WINDOW | 0x4,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    job = owned_job(module, directory/'STOP', time.time()+20); process = child(directory/'identity.json')
    try:
        info = job.assign_and_resume(process)
        until = time.time()+10
        while not (directory/'identity.json').exists():
            if time.time() >= until:
                raise TimeoutError('CPU native bootstrap identity')
            time.sleep(.02)
        request = read(directory/'identity.json'); identity = verify_job_worker(job, process, request, 'CPU_TOY')
        assert identity['member_of_exact_private_Job'] and identity['owned_lineage_verified']
        checks.update(assigned_before_resume=info['child_assigned_before_resume'], exact_private_membership=True,
                      actual_lineage=identity['lineage_kind'])
        try:
            verify_job_worker(job, process, dict(actual_worker_pid=os.getpid(), packet_sha256='CPU_TOY'), 'CPU_TOY')
            raise AssertionError('Foreign PID accepted')
        except RuntimeError:
            checks['foreign_PID_rejected_without_kill'] = True
        job.terminate(); process.wait(timeout=5); assert job.active_processes() == 0
        checks['terminate_removes_bootstrap_and_actual_worker'] = True
    finally:
        if process.poll() is None:
            job.terminate(); process.wait(timeout=5)
        job.close()
    for label, stopped, deadline in [('STOP_before_resume', True, time.time()+20), ('deadline_before_resume', False, time.time()-1)]:
        marker = directory/(label+'.json'); stop = directory/(label+'.STOP')
        if stopped:
            stop.write_text('CPU synthetic cancellation')
        job = owned_job(module, stop, deadline); process = child(marker)
        try:
            try:
                job.assign_and_resume(process); raise AssertionError('Resume despite cutoff')
            except (RuntimeError, TimeoutError):
                assert not marker.exists(); checks[label] = True
        finally:
            job.terminate(); process.wait(timeout=5); job.close()
    job = owned_job(module, directory/'unused.STOP', time.time()+20); process = child(directory/'killclose.json')
    try:
        job.assign_and_resume(process); job.close(); process.wait(timeout=5)
        checks['kill_on_close'] = process.returncode is not None
    finally:
        if process.poll() is None:
            process.kill(); process.wait(timeout=5)
        job.close()
    claim = directory/'claim.json'; exclusive_json(claim, {'owned': 'preserve'}); sha = digest(claim)
    try:
        exclusive_json(claim, {'replace': True}); raise AssertionError('Duplicate claim overwrite')
    except FileExistsError:
        assert digest(claim) == sha; checks['atomic_claim_loss_preserves_owned_receipt'] = True
    assert os.getpid() > 0; checks['foreign_current_process_alive'] = True
    save(directory/'proof.json', checks)
    save(CACHE/'native-CPU-proof.json', dict(status='passed_real_Windows_synthetic_processes_only', checks=checks,
                                          proof_path=str(directory/'proof.json'), no_budget_anchor=True, no_science=True))
    return checks


def nn_bce(logits, labels):
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)


def prospective_priorities():
    return [dict(priority=1, stage='phase_pair_best_effort_outer_sequence_1_to_10',
                 first_fits_each_whole_fold=4, all10_maximum_first_fits=40,
                 mandatory_attempt=True, all10_completion_promised=False,
                 admission='next whole fold, elapsed time only; normal max48/patience8'),
            dict(priority=2, stage='sparse_in_sample_examined_inner_GRU2_AND4_shared_baselines',
                 after_all10_only=True, first_fits=4, meta_fits=4, resource_admission_required=True),
            dict(priority=3, stage='position_audit_sparseK1_existing22', after_all10_only=True,
                 new_fits=0, inference_passes=2, resource_admission_required=True,
                 limitation='validation-selected old checkpoint; exploratory positions'),
            dict(priority=4, stage='old_reverse22_exact_archive', new_fits=0, new_inference=0),
            dict(priority=5, stage='crossfit_Q_K2_K4_LR_patience_controls', admitted=False,
                 rule='requires a later explicit ROOT resource gate and review; no automatic search')]


def pilot_spec():
    return dict(names=['phase_pair01_p32', 'sparse_k1_p32'], outer_fold=1, inner_fold=1,
                epochs_each=2, validation_inference_passes_each=3, maximum_seconds=3600,
                quality_discarded=True, train_label_BCE_allowed_for_timing_only=True,
                normalization_IO_checkpoint_forecast_measured=True,
                stop_after_pilot=True, full_stage_requires_new_affirmative_root_scope_gate=True)


def prepare():
    if (CACHE/'budget.json').exists():
        raise RuntimeError('CPU prepare cannot mutate code/packets after clock anchor')
    began = time.perf_counter(); d = snapshot(); tests = cpu_checks(d)
    accepted_receipt = Path('C:/Users/urako/.codex/worktrees/feature-fragments-gru/AIMO-Interpretability-Challenge-2026/.runtime/feature-fragments-gru-v1/preparation-receipt.json')
    audit = read(accepted_receipt); previous = {str(Path(e['path']).resolve()).lower(): e for e in audit['files']}
    source_entries = []; source_semantics = []
    for row in d['rows']:
        path = (SOURCE/row['h5_path']).resolve(); entry = previous[str(path).lower()]
        if entry['sha256'] != row['sha256'] or stamp(path) != entry['stamp']:
            raise RuntimeError('Frozen H5 changed since retained byte audit')
        source_entries.append(entry)
        import h5py
        with h5py.File(path, 'r') as h:
            sp = h['sparse_positions'][:]; roles = h['sparse_selection_roles'][:]; n = h['phase_h_n'][:]
            if not 1 <= len(sp) <= 32 or np.any(np.diff(sp) <= 0) or np.any(sp >= int(row['generated_tokens'])):
                raise ValueError('Actual sparse order/coverage')
            source_semantics.append(dict(case_id=row['case_id'], sparse_frames=len(sp), sparse_positions=sp.tolist(), sparse_roles=roles.tolist(), phase_counts=n.tolist()))
    files = source_entries+[boundary(FREEZE), boundary(JOB_SOURCE), boundary(accepted_receipt)]+[boundary(p) for p in CODE]
    files += archive_bindings(d)
    files += retained_sparse_binding(d)
    tests['scientific_stage_closed_without_gate'] = not (CACHE/'pilot/ALLOW').exists() and not (CACHE/'full/ALLOW').exists()
    save(CACHE/'cpu-checks.json', dict(status='CPU_only_passed', checks=tests, no_actual_scientific_fits=True, no_GPU_initialization=True))
    save(CACHE/'preparation-receipt.json', dict(status='CPU_ready_no_scientific_launch', cases=426, families=72, input_sha256=FREEZE_SHA,
         source_semantics=source_semantics, retained_audit_sha256=digest(accepted_receipt), current_source_stat_matches=True,
         whole_source_byte_checks='Retained audited SHA; current whole bytes rehashed on protected scientific entry and exit',
         scientific_fits=0, private_outputs=True, seconds=time.perf_counter()-began))
    files = list({os_key(e['path']): e for e in files}.values())
    for filename in ('historical-binding.json', 'retained-sparse-binding.json', 'native-CPU-proof.json'):
        files.append(boundary(CACHE/filename))
    save(CACHE/'immutable-manifest.json', dict(files=files, native_job_sha256=digest(JOB_SOURCE), code_hashes=code_hashes()))
    fold_sizes = []
    for outer in d['folds']:
        rows = rows_for(d, outer['train']+outer['validation']); splits = family_splits(rows)
        fold_sizes.append(dict(outer_fold=outer['fold'], outer_train_cases=len(rows), outer_test_cases=len(rows_for(d, outer['test'])),
                               inner_train_cases=[len(a) for a, b in splits], inner_validation_cases=[len(b) for a, b in splits]))
    historical = read(CACHE/'historical-binding.json')
    packet = dict(status='CPU_prepared_fresh_PRE_pending_no_science', series='matched-outer-sequence-v1', code_hashes=code_hashes(),
                  source_ref='1cb36f89409b72fcebd89d5d2950c8f0d677572f', branch='research/matched-outer-sequence',
                  input_freeze_sha256=FREEZE_SHA, files=[str(p) for p in CODE], manifest_sha256=digest(CACHE/'immutable-manifest.json'),
                  preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json'), cpu_checks_sha256=digest(CACHE/'cpu-checks.json'),
                  historical_binding_sha256=digest(CACHE/'historical-binding.json'),
                  data=dict(cases=426, families=72, outer_folds=10, inner_folds=3, previously_examined=True, labels_splits_unchanged=True),
                  fold_sizes=fold_sizes, candidates=configs(), first_head_candidate_count=len(configs()),
                  second_head_kinds=list(META_KINDS), optional_phase_small_baseline='phase_concat', second_head_protocols=['in_sample', 'crossfit'],
                  priorities=prospective_priorities(), pilot=pilot_spec(),
                  budget=dict(status='UNANCHORED', seconds=43200, final_reserve_seconds=3600,
                              anchor='before first reviewed protected scientific launch including startup; CPU preparation excluded',
                              no_ancestor_clock_reuse=True, reset_extension_forbidden=True),
                  method=dict(primary='Family ACC at fixed .5; equal case-mean probability within family',
                              secondary=['family balanced_accuracy', 'family logloss', 'family AUROC', 'family Brier'],
                              uncertainty='Paired stratified-family fixed-prediction bootstrap5000 seed1042; no seed/retraining/split or multiplicity coverage; examined cohort exploratory, not pristine confirmatory.',
                              first_objective='equal family → equal case → len(view)/available saved positions; all views in each completed epoch; case accumulation8 micro4views',
                              phase='Q/R/A mean+samplevariance, 36 decoder-block rows per phase, width8192; pair72 + remainder36; these are summary rows, not raw tokens',
                              sparse='30..32 selected positions, 12 retained layers, width49152; original generated indices/roles retained; K1 positions in original generated order',
                              scaler='signedlog; training-only weighted stable central float64 mean/SD; valid-coordinate position mass; floor1e-6; clip20; missing0+eight masks',
                              epoch_selection='own inner family LL, max48, patience8 or separately named24; ReduceLR .5 patience3 min1e-5; outer refit median3 own-inner bestepochs/LR traces; no outer checkpoint selection',
                              ordinary_second='First head selection solely within meta-training families → fit all those training families → freeze/export train in-sample outputs → second GRU2/4 single Linear; external validation/test families absent. Possible train-to-held input distribution shift; not actual test leakage.',
                              crossfit_second='Train-only3group folds; each first-head scaler and checkpoint selected without heldgroup labels; meta sees per-family OOF sequences. Validation/test apply meta to each of3 fold heads then average case probabilities; no full-first refit substitution.',
                              baselines='identical scalar probability access: token-mass weightedmean; C1 regularized pooledlogistic mean/std/min/max/first/last; GRU2 and GRU4. Optional phase concat includes only2/3 viewprobabilities+presence masks.',
                              dedup='First-head fit identity exacttrain/validation IDs+config+seed+fixedepoch/LR; frozen view-cache identity checkpoint/scaler provenance+ordered case IDs+config. All meta kinds share each exact first fit and frozen per-view cache; no first training multiplied by number of second heads.',
                              position_audit='fixed relative bins[0,.25,.5,.75,1] and saved roles; train in-sample vs training OOF vs validation distinguished; no scan for best test position. Old checkpoint validation-selected so retained audit exploratory.',
                              old_reverse22='exact retained original inner_oof and fit probability arrays; zero repeat inference, zero re-fit/rescore'),
                  resource_forecast=dict(status='UNMEASURED_HOLD_FULL', pilot_required=True,
                     policy='all10 old/new primary first; full scope frozen solely on measured resource forecast before new quality; no epoch cuts',
                     charges=['3inner+1outer refit per fold', '48 training epochs +49 validation passes per selected firstfit',
                              'separate measured normalization', 'checkpoint/receipt IO', 'training and validation sequence exports',
                              'crossfit firsthead multiplicity and3head validation/test inference', 'meta fitting+selection', 'paired family bootstrap',
                              'native ownership/startup/entry-exit hashing/lifecycle', '3600 protected final reserve'],
                     previous_source_scale_only_not_current_measurement=dict(phase_normalization_seconds_per249case=499, sparse_normalization_seconds_per249case=995),
                     maximum_first_fits_primary=40, maximum_first_epoch_budget_primary=1920,
                     no_claim_all_optional_controls_fit12h=True),
                  runtime=dict(native_Job_SOURCE=str(JOB_SOURCE), direct_or_verified_venv_bootstrap_child=True,
                               suspended_assignment_before_resume=True, kill_on_close=True, atomic_claim=True,
                               single_byte_gate=True, no_replay=True, no_foreign_PID_kill=True,
                               source_SHA_entry_exit_not_eachbatch=True, mutable_stat_STOP_deadline_eachbatch=True,
                               GPU_free_reserve_MiB=2500, sequential=True),
                  native_CPU_proof_sha256=digest(CACHE/'native-CPU-proof.json'),
                  allowed_stages=['CPU_prepare', 'fresh_Sol_PRE_no_history', 'USER_receives_PRE_findings', 'ROOT_positive_hash_pilot_gate',
                                  'anchor_new_clock_then_protected_timing_pilot_max60min', 'STOP_actual_resource_packet',
                                  'ROOT_current_forecast_resource_only_frozen_scope_gate', 'protected_scoped_science', 'STOP',
                                  'different_fresh_Sol_POST_no_history', 'USER_receives_POST_findings', 'one_local_privacy_aggregate_commit'],
                  old_original_source_hashes=historical['trained_source_hashes'], findings_from_prior_review_included=False)
    save(CACHE/'neutral-pre-review-packet.json', packet)
    prospective_scope = dict(series='matched-outer-sequence-v1', base_all10=['phase_pair01_p32'],
        execution_contract='best_effort_outer_sequence_v1', admission='next_whole_outer_fold_resource_only',
        secondary_after_all10_only=True,
        outer_folds=list(range(1, 11)), max_epochs=48, threshold=.5, position_audit=True,
        scope_selection='resource_only_before_new_quality',
        meta=[dict(source='sparse_k1_p32', protocol='in_sample', coverage='examined_inner22', kinds=list(META_KINDS))],
        status='PROPOSAL_ONLY_NOT_RESOURCE_APPROVED')
    save(CACHE/'prospective-minimal-scope.json', prospective_scope)
    save(CACHE/'ready-receipt.json', dict(status='CPU_READY_FRESH_PRE_REQUIRED', worktree=str(ROOT), branch='research/matched-outer-sequence',
         packet_path=str(CACHE/'neutral-pre-review-packet.json'), packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),
         code_hashes=code_hashes(), budget='UNANCHORED', scientific_fits=0, ordinary_and_crossfit_distinct=True))
    return packet


def os_key(path):
    return str(Path(path).resolve()).lower()


def pilot(device):
    guard = require_worker('pilot'); d = snapshot(); a, b = family_splits(rows_for(d, d['folds'][0]['train']+d['folds'][0]['validation']))[0]
    records = []
    for name in pilot_spec()['names']:
        c = config(name); ctx = dict(outer_fold=1, inner_fold=1, purpose='timing_only')
        model, scale, receipt, provenance = fit_first(a, [], c, device, guard, 'pilot-'+name, ctx, 1143, pilot=True, timing_validation=b)
        began = time.perf_counter(); predict_views(model, scale, b, c, device, guard, 'pilot-'+name, 'timing_final_discarded')
        final_inference = time.perf_counter()-began; model.to('cpu')
        records.append(dict(name=name, epochs=2, train_cases=len(a), validation_cases=len(b),
                            scaler_seconds=receipt['scaler_seconds'], epoch_records=[{k: v for k, v in r.items() if k != 'train_online_family_case_view_BCE'} for r in receipt['history']],
                            final_inference_seconds=final_inference, fit_total_seconds=receipt['seconds']))
        release_models()
    guard.verify_bytes()
    save(CACHE/'pilot/neutral-resource-packet.json', dict(status='timing_only_complete_STOP_required', records=records,
         quality_discarded=True, budget=budget(), packet_sha256=guard.packet_sha,
         no_outer_inference=True, no_scientific_quality_metrics=True, maximum_seconds=3600))


def resource_plan(scope, d, pilot, clock):
    """Fixed cap-based case counts; no model quality is an input to admission."""
    validate_scope(scope)
    references = {}
    for r in pilot['records']:
        epochs = r['epoch_records']
        references[r['name']] = dict(
            train=max(e['training_seconds'] for e in epochs)/r['train_cases'],
            infer=max([e['inference_seconds'] for e in epochs]+[r['final_inference_seconds']])/r['validation_cases'],
            norm=r['scaler_seconds']/r['train_cases'],
            write=max(e['checkpoint_receipt_IO_seconds'] for e in epochs),
            setup=max(0., r['fit_total_seconds']-r['scaler_seconds']-sum(e['epoch_total_seconds'] for e in epochs)))
    def fit_cost(source, train_cases, val_cases, export_cases=0):
        r = references[source]
        raw = r['norm']*train_cases+r['train']*train_cases*48+r['infer']*(val_cases*49+export_cases)+r['write']*49+r['setup']
        return dict(train_cases=train_cases, validation_cases=val_cases, export_cases=export_cases,
                    max_training_epochs=48, max_validation_passes=49 if val_cases else 0,
                    max_checkpoint_writes=49, raw_seconds=raw, safety=1.5, forecast_seconds=raw*1.5)
    folds = []; sizes = []
    for outer in d['folds']:
        tr = rows_for(d, outer['train']+outer['validation']); te = rows_for(d, outer['test'])
        splits = family_splits(tr)
        fits = [dict(kind='inner_selection', inner_fold=j, **fit_cost('phase_pair01_p32', len(a), len(b)))
                for j, (a, b) in enumerate(splits, 1)]
        fits.append(dict(kind='own_inner_derived_outer_refit', **fit_cost('phase_pair01_p32', len(tr), 0, len(te))))
        folds.append(dict(name=f'outer{outer["fold"]}', outer_fold=outer['fold'], first_fits=fits,
                          forecast_seconds=sum(f['forecast_seconds'] for f in fits)))
        sizes.append(dict(outer_fold=outer['fold'], outer_train_cases=len(tr), outer_test_cases=len(te),
            outer_train_families=len({r['family_id'] for r in tr}), outer_test_families=len(outer['test']),
            inner_train_cases=[len(a) for a, b in splits], inner_validation_cases=[len(b) for a, b in splits]))
    tr, va = family_splits(rows_for(d, d['folds'][0]['train']+d['folds'][0]['validation']))[0]
    meta_fits = [fit_cost('sparse_k1_p32', len(a), len(b)) for a, b in family_splits(tr)]
    meta_fits.append(fit_cost('sparse_k1_p32', len(tr), 0, len(tr)+len(va)))
    meta = dict(name='ordinary_inner_GRU2_GRU4_shared_baselines', first_fits=meta_fits,
        shared_first_fit_count=4, meta_fit_count=4, meta_fit_allowance_seconds=240., meta_unmeasured=True,
        forecast_seconds=sum(f['forecast_seconds'] for f in meta_fits)+240.)
    position = dict(name='retained_sparse_positions', first_fits=0, inference_cases=len(tr)+len(va),
        forecast_seconds=references['sparse_k1_p32']['infer']*(len(tr)+len(va))*1.5+30.,
        model_load_allowance_seconds=30., model_load_unmeasured=True)
    return dict(contract='best_effort_outer_sequence_v1', scope_sha256=object_sha(scope),
        pilot_resource_sha256=digest(CACHE/'pilot/neutral-resource-packet.json'),
        budget_sha256=digest(CACHE/'budget.json'), fold_plans=folds, exact_fold_sizes=sizes,
        secondary_plans=[meta, position], tail_seconds=2820.,
        tail=dict(lifecycle_hash_IO=1800., paired_bootstrap=900., private_serialization=120., unmeasured_heuristics=True),
        work_cutoff_unix=clock['scientific_end_unix']-2820., final_end_unix=clock['absolute_deadline_unix'],
        final_reserve_seconds=3600, safety=1.5, references=references,
        primary_all10_forecast_seconds=sum(f['forecast_seconds'] for f in folds),
        all10_completion_promised=False, admission='next_whole_outer_fold_resource_only',
        no_quality_inputs=True, pilot_weights_reuse=False,
        limitation='Two epochs; case-linear timing and 1.5 safety are estimates, not time bounds. No cap or patience changes.')


def validate_resource_plan(scope, value):
    expected = resource_plan(scope, snapshot(), read(CACHE/'pilot/neutral-resource-packet.json'), budget())
    if value != expected:
        raise ValueError('Exact whole-fold timing/counts/cutoff contract changed')


def resource_forecast(scope):
    value = resource_plan(scope, snapshot(), read(CACHE/'pilot/neutral-resource-packet.json'), budget())
    save(CACHE/'current-resource-forecast.json', value)
    return value


def full(device):
    guard = require_worker('full'); d = snapshot()
    gate = read(CACHE/'full/root-gate.json'); resource = read(gate['forecast_path'])
    records, completed = base_all10(config('phase_pair01_p32'), d, device, guard, resource)
    omissions = []; secondary = {}
    if len(completed) == 10:
        for item, plan in zip(guard.scope['meta'], resource['secondary_plans'][:1]):
            if admit_whole_unit(guard, plan, completed):
                secondary.update(meta_series(item, d, device, guard))
            else:
                omissions.append(dict(stage=plan['name'], reason='next_whole_meta_cap_forecast_exceeds_remaining'))
        plan = resource['secondary_plans'][1]
        if admit_whole_unit(guard, plan, completed):
            position_audit(d, device, guard)
        else:
            omissions.append(dict(stage=plan['name'], reason='whole_position_export_forecast_exceeds_remaining'))
    else:
        omissions = [dict(stage=p['name'], reason='primary_all10_not_completed') for p in resource['secondary_plans']]
    # Admission/routing is now finished; only now read old/new held predictions for metrics.
    validate_completed_records(d, records, completed)
    evaluated_rows = rows_for(d, [f for s in d['folds'] if s['fold'] in completed for f in s['test']])
    aggregate = dict(completed_outer_folds=completed, cases=len(evaluated_rows),
        families=len({r['family_id'] for r in evaluated_rows}), complete72familyOOF=len(completed) == 10,
        coverage='complete72familyOOF' if len(completed) == 10 else 'incomplete_outer_fold_prefix',
        cohort='previously_examined_exploratory', post_review_accepted=False,
        secondary=secondary, resource_omissions=omissions,
        historical_full_reference=dict(families=72, correct=54, accuracy=.75,
            role='separate historical reference; partial comparison uses only identical completed folds'))
    if records:
        old_path = read(CACHE/'historical-binding.json')['old_OOF_path']
        aligned_old = {r['case_id']: r for r in read(old_path)}
        by_id = {r['case_id']: r for r in records}; ids = [r['case_id'] for r in evaluated_rows]
        old_metric, family_ids, y, reference = scores(evaluated_rows, [aligned_old[i]['probability'] for i in ids])
        metric, families, yy, pp = scores(evaluated_rows, [by_id[i]['probability'] for i in ids])
        if families != family_ids or not np.array_equal(y, yy):
            raise ValueError('Paired family metric unit/alignment mismatch')
        aggregate['matched_completed_folds'] = dict(old=old_metric, phase_pair01_p32=metric,
            paired_family_CI=paired_family_ci(y, pp, reference),
            limitation='Fixed predictions, examined cohort; no retraining/seed/split or multiplicity uncertainty')
    guard.verify_bytes(); save(STUDY/'result.json', aggregate)
    save(CACHE/'full/receipt.json', dict(status='science_complete_fresh_POST_required' if len(completed) == 10 else 'resource_stopped_partial_fresh_POST_required',
        code_hashes=code_hashes(), scope=guard.scope, completed_outer_folds=completed,
        result_sha256=digest(STUDY/'result.json'), post_review_accepted=False))

def recovery_unit(device):
    import os
    from research.matched_sequence__support import recovery_output_inventory, recovery_produced_outputs, exclusive_json
    guard = require_worker('recovery'); d = snapshot(); unit = os.environ['MATCHED_SEQUENCE_UNIT']
    output_before = recovery_output_inventory()
    index = read(CACHE/'recovery-02-reuse-index.json')
    REUSE_INDEX.update({r['key']: r for r in index['records']})
    if unit.startswith('outer'):
        number = int(unit[5:]); outer = d['folds'][number-1]
        train = rows_for(d, outer['train']+outer['validation']); receipts = []; inner_records = []
        for j, (a, b) in enumerate(family_splits(train), 1):
            ctx = dict(outer_fold=number, purpose='base_inner', inner_fold=j)
            model, scale, receipt, provenance = first_cached(a, b, config('phase_pair01_p32'), device, guard, ctx, 1142+number+100*(j-1))
            # Reused probabilities load from their approved disk cache, without model inference.
            model.to(device)
            inner_records.extend(annotate(cached_views(model, scale, b, config('phase_pair01_p32'), device, guard, receipt['name'], 'base_inner_validation', provenance), receipt, number))
            receipts.append(receipt); model.to('cpu'); release_models(); del model, scale, provenance
        selection = dict(outer_fold=number, schedule=derive_schedule(receipts), receipt_names=[r['name'] for r in receipts])
        target = RECOVERY_ROOT/'selection'/f'phase_pair01_p32-outer{number}.json'
        if target.exists():
            raise RuntimeError('Recovery selection already attempted')
        save(target, dict(inner_predictions=inner_records, selection=selection))
        ctx = dict(outer_fold=number, purpose='base_outer_refit', excluded_families=outer['test'])
        model, scale, receipt, provenance = first_cached(train, [], config('phase_pair01_p32'), device, guard, ctx, 3142+number, selection['schedule'])
        test = rows_for(d, outer['test']); model.to(device)
        records = annotate(cached_views(model, scale, test, config('phase_pair01_p32'), device, guard, receipt['name'], 'sealed_outer', provenance), receipt, number)
        validate_completed_records(d, records, [number])
        target = RECOVERY_ROOT/'sealed'/f'phase_pair01_p32-outer{number}.json'
        if target.exists():
            raise RuntimeError('Recovery outer endpoint already exists')
        save(target, records); release_models()
    elif unit == 'meta':
        for item in guard.scope['meta']:
            meta_series(item, d, device, guard)
    elif unit == 'positions':
        position_audit(d, device, guard)
    elif unit == 'aggregate':
        state = read(RECOVERY_ROOT/'completed-coverage.json'); completed = state['completed_outer_folds']; records = []
        for number in completed:
            folder = CACHE/'sealed' if number <= 3 else RECOVERY_ROOT/'sealed'
            path = folder/f'phase_pair01_p32-outer{number}.json'
            if digest(path) != state['endpoint_sha256_by_fold'][str(number)]:
                raise RuntimeError('Completed sealed endpoint changed before aggregation')
            records.extend(read(path))
        validate_completed_records(d, records, completed)
        rows = rows_for(d, [f for s in d['folds'] if s['fold'] in completed for f in s['test']])
        old = {r['case_id']: r for r in read(read(CACHE/'historical-binding.json')['old_OOF_path'])}
        new = {r['case_id']: r for r in records}; ids = [r['case_id'] for r in rows]
        old_metric, families, y, reference = scores(rows, [old[i]['probability'] for i in ids])
        metric, new_families, yy, pp = scores(rows, [new[i]['probability'] for i in ids])
        if families != new_families or not np.array_equal(y, yy):
            raise ValueError('Recovery paired family mismatch')
        target = STUDY/'recovery-02-result.json'
        if target.exists():
            raise RuntimeError('Recovery result cannot be overwritten')
        save(target, dict(status='fresh_POST_required_unaccepted', completed_outer_folds=completed,
            cases=len(rows), families=len(families), complete72familyOOF=len(completed) == 10,
            matched_completed_folds=dict(old=old_metric, phase_pair01_p32=metric, paired_family_CI=paired_family_ci(y, pp, reference)),
            historical_full_reference=dict(families=72, correct=54, accuracy=.75, separate_reference=True),
            resource_omissions=state['omissions'], post_review_accepted=False))
    else:
        raise RuntimeError('Unknown recovery unit')
    guard.verify_bytes()
    outputs = recovery_produced_outputs(unit, guard.scope, output_before)
    endpoint = RECOVERY_ROOT/'sealed'/f'phase_pair01_p32-outer{number}.json' if unit.startswith('outer') else None
    exclusive_json(RECOVERY_ROOT/unit/'unit-complete.json', dict(stage='recovery', unit=unit, status='complete', no_acceptance=True,
        endpoint_sha256=digest(endpoint) if endpoint else object_sha(outputs),
        outputs=outputs, output_manifest_sha256=object_sha(outputs),
        launch_claim_sha256=digest(RECOVERY_ROOT/unit/'launch-claim.json'),
        packet_sha256=guard.packet_sha, code_hashes=code_hashes()))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare', 'pilot', 'full', 'recovery', 'forecast', '_worker'])
    parser.add_argument('--stage', choices=['pilot', 'full', 'recovery']); parser.add_argument('--device', default='cuda'); parser.add_argument('--scope')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(); print(json.dumps(read(CACHE/'ready-receipt.json'), indent=2))
    elif args.command == 'forecast':
        print(json.dumps(resource_forecast(read(args.scope)), indent=2))
    elif args.command == '_worker':
        try:
            (pilot if args.stage == 'pilot' else recovery_unit if args.stage == 'recovery' else full)(args.device)
        except BaseException as error:
            record_stop(str(error));
            import traceback
            traceback.print_exc(file=sys.stderr); raise
    else:
        supervised(args.command, args.device)


if __name__ == '__main__':
    main()
