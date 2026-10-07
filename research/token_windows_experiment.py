"""Preparation and separately gated pilot/study: no automatic launch after audit."""
from __future__ import annotations
import argparse
from collections import defaultdict
import importlib.util
import json
import os
import subprocess
import sys
import time
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from research.token_windows__support import (BUDGET_SECONDS, CACHE, CODE, FINAL_RESERVE_SECONDS, PILOT_SECONDS,
    FREEZE_SHA, ROOT, STUDY, budget, cache_dir, check_time, code_hashes, digest, read,
    require_gate, require_resource_gate, recompute_forecast, scope_forecast, rows_for, save, snapshot)
from research.token_windows_features import audit, window_slices
from research.token_windows_predictor import fit, predict, scores

CANDIDATES = [dict(name='length_metadata', width=None), dict(name='output_windows_32', width=32)]
OPTIONAL_CANDIDATES = [dict(name='output_windows_' + str(w), width=w) for w in (8,128)]
JOB_SOURCE = __import__('pathlib').Path('C:/Dev/AIMO-geometry-gru-study/research/geometry_gru_support.py')
MAX_EPOCHS = 160

def prepared_bytes_guard():
    """Cheap full cache byte checks at each protected process entry, not every batch."""
    for item in read(CACHE / 'preparation-receipt.json')['source_checks']:
        directory = cache_dir(item)
        for filename, key in [('output.npy', 'output_sha256'), ('meta.json', 'meta_sha256')]:
            if digest(directory / filename) != item[key]:
                raise RuntimeError('Reviewed private input cache changed')

def prepare():
    if (CACHE/'budget.json').exists():
        raise RuntimeError('Original prepare cannot overwrite active anchored series; use prepare_revision')
    receipt_path = CACHE / 'preparation-receipt.json'
    receipt = read(receipt_path) if receipt_path.exists() else audit()
    snapshot()
    prepared_bytes_guard()
    packet = dict(experiment_id='token-windows-v1', status='ready_for_new_independent_PRE_no_fits',
        code_hashes=code_hashes(), input_freeze_sha256=FREEZE_SHA,
        prior_PRE_packet_sha256='36959d0b14a254d0d966db19efb42f3051067386bca9126bd508959bfefe9e93',
        prior_PRE_receipt_sha256=digest(CACHE / 'independent-pre-review-receipt.json'),
        technical_delta_receipt_sha256=digest(CACHE / 'technical-delta-receipt.json'),
        technical_delta_scope='Process cleanup/STOP/GPU allocation preflight/bounded pilot/current resource admission only; scientific AST unchanged',
        preparation_receipt_sha256=digest(CACHE / 'preparation-receipt.json'),
        plan_sha256=digest(STUDY / 'PLAN_RU.md'), external_windows_job_source=str(JOB_SOURCE),
        external_windows_job_source_sha256=digest(JOB_SOURCE), candidates=CANDIDATES,
        max_epochs=MAX_EPOCHS, maximum_scientific_fits=203,
        new_budget=dict(seconds=BUDGET_SECONDS, final_reserve_seconds=FINAL_RESERVE_SECONDS,
            anchor='first protected scientific pilot', automatic_extension=False,
            user_authorized_12h=True, old_budgets_reused=False),
        data=dict(cases=426, families=72, classes={'0':36, '1':36}, same_10_outer_folds=True,
            full_token_output=True, full_token_geometry_audited=True, full_token_h=False),
        method=dict(initial_features='output_metrics first3 on ALL generated positions',
            windows='uniform deterministic max4 nonoverlap; eachshortcase retained with1partialwindow',
            shared_encoder='GRU16 then linear; metadata logistic',
            aggregation='mean probabilities windows -> cases -> families; threshold fixed0.5',
            loss='BCE weighted equally family/case/window',
            normalization='family/case/window/token weighted mean variance within currenttrainonly; noPCA',
            selection='3innerfamilyfolds seed1042; checkpointbestfamilyLL; outerepoch/LRfrominneronly',
            metrics='pooled family ACC+BA primary; LL/AUROC; fixed OOF paired classstratified familybootstrap'),
        pilot=dict(outer_fold=1, inner_fold=1, candidates=['length_metadata','output_whole','output_windows_128'],
            epochs=2, maximum_fits=3, maximum_wall_seconds=PILOT_SECONDS,
            use='resource timings only; discard pilot learned predictions'),
        executed=dict(scientific_training=0, scientific_evaluation=0),
        limitations=['Previously explored cohort; not pristine test',
            'Fixed OOF bootstrap excludes retraining/CV uncertainty and multiplicity',
            'Historical phase_0_h is promptQ summary not tokenresponse feature; samecohort contextualcomparison only',
            'Further feature/parameter expansion requires inneronly evidence and new PRE of exact added method'])
    save(CACHE / 'neutral-pre-review-packet.json', packet)
    save(STUDY / 'result.json', dict(status='prepared_awaiting_independent_PRE', scientific_fits=0,
        input_freeze_sha256=FREEZE_SHA, cases=426, families=72,
        full_token_h_available=False, full_token_geometry_available=True, full_token_output_available=True,
        planned_candidates=CANDIDATES, new_budget_seconds=BUDGET_SECONDS,
        private_packet_sha256=digest(CACHE / 'neutral-pre-review-packet.json'),
        preparation_seconds=receipt['seconds']))
    return packet

def prepare_revision():
    snapshot()
    prepared_bytes_guard()
    original_budget = read(CACHE/'budget.json')
    old_packet = read(CACHE/'history/pre-67240a61/neutral-pre-review-packet.json')
    assert original_budget['packet_sha256'] == digest(CACHE/'history/pre-67240a61/neutral-pre-review-packet.json')
    assert digest(CACHE/'budget.json') == (CACHE/'budget-anchor-sha256.txt').read_text().strip()
    packet = dict(old_packet, status='scientific_revision_requires_fresh_exact_PRE',scientific_revision=True,
        code_hashes=code_hashes(), plan_sha256=digest(STUDY/'REVISION_RU.md'),
        plan_path='experiments/token-windows-v1/REVISION_RU.md',
        budget_anchor_packet_sha256=original_budget['packet_sha256'],immutable_budget_sha256=digest(CACHE/'budget.json'),
        immutable_budget_anchor_sha256=digest(CACHE/'budget-anchor-sha256.txt'),
        pilot_receipt_sha256=digest(CACHE/'pilot-receipt.json'),
        prior_exact_packet_sha256=digest(CACHE/'history/pre-67240a61/neutral-pre-review-packet.json'),
        candidates=CANDIDATES,optional_candidates=OPTIONAL_CANDIDATES,
        core_candidate_set_uniform_all_folds=True,inner_selected_candidates=[c['name'] for c in CANDIDATES],
        excluded_before_quality=[dict(name='output_whole',reason='Actual resource-only pilot forecast exceeds immutable budget')],
        optional_policy='After complete all10fold core, process window8 then128 each all10fold; admit using actual clock and immutable pilot resource forecast only; never pilot/outer quality; not part of inner_selected',
        maximum_scientific_fits=163,maximum_core_fits=80,maximum_optional_fits=80,
        new_budget=dict(old_packet['new_budget'],anchor_already_started=True,started_unix=original_budget['started_unix'],
            absolute_deadline_unix=original_budget['absolute_deadline_unix'],automatic_extension=False),
        executed=dict(scientific_training=3,resource_pilot_only=True,learned_predictions_discarded=True,full_study=0),
        technical_delta_scope='Prior accepted technical safety fixes remain; this candidate-scope revision requires fresh independent scientific PRE',
        comparison_reference='output_windows_32; no new matched whole-response comparison',
        limitations=old_packet['limitations']+['Whole endpoint omitted before quality for resource feasibility; cannot claim window benefit vs whole or augmentation causality'])
    save(CACHE/'neutral-pre-review-packet.json',packet)
    core = scope_forecast(CANDIDATES)
    remaining = original_budget['absolute_deadline_unix']-time.time()-FINAL_RESERVE_SECONDS
    forecast = dict(status='awaiting_fresh_revision_PRE_and_root_resource_gate',
        packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),pilot_sha256=digest(CACHE/'pilot-receipt.json'),
        absolute_deadline_unix=original_budget['absolute_deadline_unix'],
        conservative_projected_scientific_seconds=core['projected_scientific_seconds'],
        remaining_scientific_seconds=remaining,fits_within_remaining_budget=core['projected_scientific_seconds']<=remaining,
        maximum_remaining_fits=80,core_details=core,
        all_four_endpoint_forecast=scope_forecast(CANDIDATES+OPTIONAL_CANDIDATES),
        optional_endpoint_forecasts=[scope_forecast([c]) for c in OPTIONAL_CANDIDATES],
        selection_basis='Resource clock/timing only; no scientific quality consulted')
    save(CACHE/'revision-resource-forecast.json',forecast)
    return dict(packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),forecast=forecast)

def inner_splits(d, outer):
    ids = sorted(outer['train'] + outer['validation'])
    y = [d['family_labels'][f] for f in ids]
    result = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=1042).split(ids, y):
        tr, va = [ids[int(i)] for i in a], [ids[int(i)] for i in b]
        assert not set(tr) & set(va) and not set(tr + va) & set(outer['test'])
        result.append((tr, va))
    return result

def pilot(device):
    require_gate('pilot')
    prepared_bytes_guard()
    d = snapshot()
    train_ids, val_ids = inner_splits(d, d['folds'][0])[0]
    data = []
    for name in ['length_metadata', 'output_whole', 'output_windows_128']:
        c = next(c for c in CANDIDATES if c['name'] == name)
        _, _, receipt = fit(rows_for(d, train_ids), rows_for(d, val_ids), c, device,
            CACHE / ('pilot-' + name + '.json'), max_epochs=2)
        data.append(dict(name=name, seconds=receipt['seconds'], epochs=len(receipt['history']),
            maximum_epoch_reserved_bytes=max((x.get('peak_reserved_bytes', 0) for x in receipt['history']), default=0),
            minimum_observed_cuda_free_bytes=receipt['minimum_observed_cuda_free_bytes']))
    value = dict(status='timing_only_complete', scientific_fits=3, predictions_discarded=True,
        absolute_deadline_unix=budget()['absolute_deadline_unix'], records=data)
    save(CACHE / 'pilot-receipt.json', value)
    projected = recompute_forecast(value)
    remaining = max(0., budget()['absolute_deadline_unix'] - time.time() - FINAL_RESERVE_SECONDS)
    save(CACHE / 'resource-forecast.json', dict(status='awaiting_root_resource_gate',
        packet_sha256=digest(CACHE / 'neutral-pre-review-packet.json'),
        pilot_sha256=digest(CACHE / 'pilot-receipt.json'),
        absolute_deadline_unix=budget()['absolute_deadline_unix'],
        conservative_projected_scientific_seconds=projected, remaining_scientific_seconds=remaining,
        fits_within_remaining_budget=projected <= remaining,
        forecast_policy='40fits perhead; all160epochs;1.5xactual; shortwindows use128timing',
        maximum_remaining_fits=200))
    return value

def persist_model(path, model, scaler, receipt):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
        scaler_mean=scaler.mean, scaler_std=scaler.std,
        fitted_families=scaler.fitted_families, receipt=receipt), path)

def study(device):
    require_resource_gate()
    prepared_bytes_guard()
    d = snapshot()
    oof, selections = [], []
    completed_endpoint_folds = 0
    save(STUDY / 'result.json', dict(status='running', complete=False, cases=426, families=72,
        input_freeze_sha256=FREEZE_SHA, completed_endpoint_folds=0))
    for outer in d['folds']:
        outer_no = outer['fold']
        per_candidate, outer_predictions, refit_plans = {}, {}, {}
        for c in CANDIDATES:
            records, inner_rows, inner_prob = [], [], []
            for k, (tr, va) in enumerate(inner_splits(d, outer), 1):
                name = f"outer{outer_no}-{c['name']}-inner{k}"
                path = CACHE / 'fits' / (name + '.json')
                if path.exists():
                    raise RuntimeError('Attempt already exists; refuse silent overwrite/restart')
                model, scale, r = fit(rows_for(d, tr), rows_for(d, va), c, device, path)
                p = predict(model, scale, rows_for(d, va), c, device)
                records.append(r)
                inner_rows.extend(rows_for(d, va))
                inner_prob.extend(p.tolist())
                persist_model(CACHE / 'checkpoints' / (name + '.pt'), model, scale, r)
                save(CACHE / 'inner-predictions' / (name + '.json'), [dict(
                    case_id=row['case_id'], family_id=row['family_id'], label=int(row['historical_robust']=='True'),
                    outer_fold=outer_no, inner_fold=k, probability=float(prob)) for row,prob in zip(rows_for(d,va),p)])
                del model
            metric, _, _, _ = scores(inner_rows, inner_prob)
            epochs = max(1, int(np.median([r['best_epoch'] for r in records])))
            lr_plan = [float(np.median([r['history'][min(e, len(r['history'])-1)]['lr'] for r in records])) for e in range(epochs)]
            freeze = dict(outer_fold=outer_no, candidate=c, inner_family_metrics=metric,
                outer_refit_epochs=epochs, outer_refit_lr_plan=lr_plan,
                test_predictions_seen=False, source_inner_receipts=[digest(CACHE/'fits'/f"outer{outer_no}-{c['name']}-inner{k}.json") for k in (1,2,3)])
            save(CACHE / 'selections' / f"outer{outer_no}-{c['name']}.json", freeze)
            selections.append(freeze)
            per_candidate[c['name']] = metric
            refit_plans[c['name']] = (epochs, lr_plan)
        # Freeze all method choices before any current-fold outer predictions.
        chosen = min(per_candidate, key=lambda name: (per_candidate[name]['logloss'], name))
        save(CACHE / 'nested-selection' / f'outer{outer_no}.json', dict(
            chosen=chosen, inner_metrics=per_candidate, criterion='pooled innerfamilyLL',
            current_fold_outer_predictions_seen=False))
        for c in CANDIDATES:
            epochs, lr_plan = refit_plans[c['name']]
            name = f"outer{outer_no}-{c['name']}-refit"
            if (CACHE / 'fits' / (name + '.json')).exists():
                raise RuntimeError('Refit attempt already exists; no overwrite/restart')
            model, scale, r = fit(rows_for(d, outer['train'] + outer['validation']), [], c, device,
                CACHE / 'fits' / (name + '.json'), fixed_epochs=epochs, seed=4200+outer_no, lr_plan=lr_plan)
            persist_model(CACHE / 'checkpoints' / (name + '.pt'), model, scale, r)
            test_rows = rows_for(d, outer['test'])
            probabilities = predict(model, scale, test_rows, c, device)
            rows = [dict(model=c['name'], outer_fold=outer_no, case_id=row['case_id'],
                family_id=row['family_id'], label=int(row['historical_robust']=='True'), probability=float(prob))
                for row,prob in zip(test_rows, probabilities)]
            outer_predictions[c['name']] = rows
            oof.extend(rows)
            completed_endpoint_folds += 1
            save(CACHE / 'oof.json', oof)
            save(STUDY / 'result.json', dict(status='running', complete=False, cases=426, families=72,
                input_freeze_sha256=FREEZE_SHA, completed_endpoint_folds=completed_endpoint_folds,
                latest_completed=dict(outer_fold=outer_no, candidate=c['name'])))
            del model
            print('Completed:', outer_no, c['name'], flush=True)
        oof.extend([dict(r, model='inner_selected') for r in outer_predictions[chosen]])
        save(CACHE / 'oof.json', oof)
    save(CACHE / 'selection-receipt.json', selections)
    save(CACHE/'core-completion-resource-receipt.json',dict(core_complete=True,
        completed_endpoint_folds=completed_endpoint_folds,actual_core_fits=len(list((CACHE/'fits').glob('*.json'))),
        immutable_deadline_unix=budget()['absolute_deadline_unix'],completed_unix=time.time(),
        oof_sha256=digest(CACHE/'oof.json'),quality_used_for_optional_admission=False))
    skipped = []
    optional_authorized = read(CACHE/'root-resource-gate.json').get('optional_extensions_authorized') is True
    for config in OPTIONAL_CANDIDATES:
        check_time()
        forecast = scope_forecast([config])
        remaining = budget()['absolute_deadline_unix']-time.time()-FINAL_RESERVE_SECONDS
        admit = optional_authorized and forecast['projected_scientific_seconds']<=remaining
        decision = dict(candidate=config,admitted=admit,root_authorized=optional_authorized,
            forecast=forecast,current_remaining_scientific_seconds=remaining,checked_unix=time.time(),
            criterion='Immutable pilot/case count/current clock only; no quality routing')
        save(CACHE/'optional-admission'/f"{config['name']}.json",decision)
        if not admit:
            skipped.append(dict(name=config['name'],reason='resource_budget_or_root_scope',
                projected_seconds=forecast['projected_scientific_seconds'],remaining_seconds=remaining))
            continue
        oof = run_optional_endpoint(d,config,device,oof)
    save(CACHE/'optional-skips.json',skipped)
    return finalize()

def run_optional_endpoint(d,config,device,oof):
    """One fixed optional head across all outer folds; selection uses its own inner folds."""
    for outer in d['folds']:
        outer_no=outer['fold']
        records=[]
        for k,(tr,va) in enumerate(inner_splits(d,outer),1):
            name=f"outer{outer_no}-{config['name']}-inner{k}"
            path=CACHE/'fits'/(name+'.json')
            if path.exists():
                raise RuntimeError('Optional fit already exists; no duplicate overwrite')
            model,scale,receipt=fit(rows_for(d,tr),rows_for(d,va),config,device,path)
            probabilities=predict(model,scale,rows_for(d,va),config,device)
            records.append(receipt)
            persist_model(CACHE/'checkpoints'/(name+'.pt'),model,scale,receipt)
            save(CACHE/'inner-predictions'/(name+'.json'),[dict(case_id=r['case_id'],family_id=r['family_id'],
                label=int(r['historical_robust']=='True'),outer_fold=outer_no,inner_fold=k,probability=float(p))
                for r,p in zip(rows_for(d,va),probabilities)])
            del model
        epochs=max(1,int(np.median([r['best_epoch'] for r in records])))
        lr_plan=[float(np.median([r['history'][min(e,len(r['history'])-1)]['lr'] for r in records])) for e in range(epochs)]
        save(CACHE/'selections'/f"outer{outer_no}-{config['name']}.json",dict(
            outer_fold=outer_no,candidate=config,outer_refit_epochs=epochs,outer_refit_lr_plan=lr_plan,
            method_selected_before_own_outer_predictions=True,not_part_of_inner_selected=True,
            source_inner_receipts=[digest(CACHE/'fits'/f"outer{outer_no}-{config['name']}-inner{k}.json") for k in (1,2,3)]))
        name=f"outer{outer_no}-{config['name']}-refit"
        path=CACHE/'fits'/(name+'.json')
        if path.exists():
            raise RuntimeError('Optional refit already exists; no duplicate overwrite')
        model,scale,receipt=fit(rows_for(d,outer['train']+outer['validation']),[],config,device,path,
            fixed_epochs=epochs,seed=4200+outer_no,lr_plan=lr_plan)
        persist_model(CACHE/'checkpoints'/(name+'.pt'),model,scale,receipt)
        test_rows=rows_for(d,outer['test'])
        probabilities=predict(model,scale,test_rows,config,device)
        oof.extend(dict(model=config['name'],outer_fold=outer_no,case_id=r['case_id'],family_id=r['family_id'],
            label=int(r['historical_robust']=='True'),probability=float(p)) for r,p in zip(test_rows,probabilities))
        save(CACHE/'oof.json',oof)
        del model
        print('Completed optional:',outer_no,config['name'],flush=True)
    return oof

def finalize():
    records = read(CACHE / 'oof.json')
    d = snapshot()
    results = {}
    family_arrays = {}
    completed_optional = [c['name'] for c in OPTIONAL_CANDIDATES if any(r['model']==c['name'] for r in records)]
    for name in [c['name'] for c in CANDIDATES] + ['inner_selected'] + completed_optional:
        rs = [r for r in records if r['model'] == name]
        if len(rs) != 426 or len({r['case_id'] for r in rs}) != 426:
            raise ValueError('OOF case coverage')
        expected = {f:s['fold'] for s in d['folds'] for f in s['test']}
        for r in rs:
            assert r['outer_fold'] == expected[r['family_id']]
            assert r['label'] == d['family_labels'][r['family_id']]
        rows = [dict(family_id=r['family_id'], historical_robust='True' if r['label'] else 'False') for r in rs]
        metric, ids, y, p = scores(rows, [r['probability'] for r in rs])
        rng = np.random.default_rng(4206)
        boot = []
        ce = -(y * np.log(np.clip(p,1e-7,1-1e-7)) + (1-y)*np.log(np.clip(1-p,1e-7,1-1e-7)))
        for _ in range(2000):
            ix = np.r_[rng.choice(np.flatnonzero(y==0),36), rng.choice(np.flatnonzero(y==1),36)]
            boot.append([float(np.mean((p[ix]>=.5)==y[ix])), float(ce[ix].mean())])
        intervals = np.quantile(boot,[.025,.975],axis=0)
        metric['fixed_OOF_family_accuracy_CI95'] = intervals[:,0].tolist()
        metric['fixed_OOF_family_BA_CI95'] = intervals[:,0].tolist()
        metric['fixed_OOF_family_logloss_CI95'] = intervals[:,1].tolist()
        results[name] = metric
        family_arrays[name] = (ids,y,p,ce)
    paired = {}
    base_ids,base_y,base_p,base_ce = family_arrays['output_windows_32']
    for name,(ids,y,p,ce) in family_arrays.items():
        assert ids == base_ids and np.array_equal(y,base_y)
        delta_acc = ((p>=.5)==y).astype(float)-((base_p>=.5)==y).astype(float)
        delta_ll = base_ce-ce
        rng = np.random.default_rng(4206)
        boot = []
        for _ in range(2000):
            ix = np.r_[rng.choice(np.flatnonzero(y==0),36),rng.choice(np.flatnonzero(y==1),36)]
            boot.append([float(delta_acc[ix].mean()),float(delta_ll[ix].mean())])
        ci = np.quantile(boot,[.025,.975],axis=0)
        paired[name] = dict(reference='output_windows_32', accuracy_gain=float(delta_acc.mean()),
            logloss_reduction=float(delta_ll.mean()), fixed_OOF_accuracy_gain_CI95=ci[:,0].tolist(),
            fixed_OOF_logloss_reduction_CI95=ci[:,1].tolist())
    value = dict(status='completed_awaiting_new_independent_POST', cases=426, families=72,
        input_freeze_sha256=FREEZE_SHA, code_hashes=code_hashes(), metrics=results, paired_vs_window32=paired,
        budget=budget(), scientific_fits=3+len(list((CACHE/'fits').glob('*.json'))),
        private_oof_sha256=digest(CACHE / 'oof.json'),
        excluded_whole_before_quality=True,no_matched_whole_response_comparison=True,
        completed_optional_endpoints=completed_optional,skipped_optional_endpoints=read(CACHE/'optional-skips.json'),
        inner_selected_uniform_candidates=[c['name'] for c in CANDIDATES],
        limitations=['Exploratory previously examined cohort', 'Fixed OOF CI excludes retraining/CV uncertainty/multiplicity',
            'No new whole endpoint; cannot infer benefit versus whole or augmentation causality'])
    save(STUDY / 'result.json', value)
    return value

def wait_owned(process, deadline):
    """Only observe the owned child; cleanup performs termination on any stop."""
    while True:
        if (CACHE / 'STOP').exists():
            return dict(status='stop_requested', finished_unix=time.time())
        remaining = deadline - time.time()
        if remaining <= 0:
            return dict(status='hard_timeout', finished_unix=time.time())
        try:
            code = process.wait(timeout=min(.25, remaining))
            return dict(status='exited', returncode=code, finished_unix=time.time())
        except subprocess.TimeoutExpired:
            continue

def record_stop(value):
    """Preserve an already written human STOP or earlier failure verbatim."""
    try:
        with (CACHE / 'STOP').open('x', encoding='utf-8') as f:
            f.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    except FileExistsError:
        pass

def cleanup_owned(job, process, receipt):
    """Always close the job and save the receipt, including unassigned child failures."""
    errors = []
    closed, child_dead = False, process is None
    try:
        if process is not None:
            try:
                if process.poll() is None:
                    job.terminate()
            except BaseException as e:
                errors.append(dict(step='job_terminate', error_type=type(e).__name__, error=str(e)))
            finally:
                # This Popen handle belongs to this exact child even if job assignment failed.
                try:
                    if process.poll() is None:
                        process.kill()
                except BaseException as e:
                    errors.append(dict(step='owned_handle_kill', error_type=type(e).__name__, error=str(e)))
                finally:
                    try:
                        process.wait(timeout=30)
                        child_dead = process.poll() is not None
                    except BaseException as e:
                        errors.append(dict(step='owned_handle_wait', error_type=type(e).__name__, error=str(e)))
    finally:
        try:
            job.close()
            closed = True
        except BaseException as e:
            errors.append(dict(step='job_close', error_type=type(e).__name__, error=str(e)))
        finally:
            receipt.update(cleanup_complete=closed and child_dead, owned_child_exited=child_dead,
                job_closed=closed, cleanup_errors=errors)
            if not receipt['cleanup_complete']:
                record_stop(dict(reason='owned_cleanup_incomplete', cleanup_errors=errors))
            save(CACHE / ('supervisor-' + receipt['stage'] + '.json'), receipt)
    return receipt

def supervised(stage, device):
    require_gate(stage)
    if digest(JOB_SOURCE) != read(CACHE / 'neutral-pre-review-packet.json')['external_windows_job_source_sha256']:
        raise RuntimeError('Reviewed external process helper changed')
    if (CACHE / ('supervisor-' + stage + '.json')).exists():
        raise RuntimeError('Protected stage already started; no duplicate launch')
    if stage == 'study':
        require_resource_gate()
    spec = importlib.util.spec_from_file_location('token_window_job_helpers', JOB_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    job = None
    process = None
    receipt = dict(stage=stage, status='preparing', packet_sha256=digest(CACHE / 'neutral-pre-review-packet.json'))
    try:
        job = module.WindowsTrainingJob()
        # Budget starts after fail-closed JobObject creation and before first pilot child.
        if stage == 'pilot':
            if (CACHE / 'budget.json').exists():
                raise RuntimeError('New scientific budget already anchored')
            started = time.time()
            anchor = dict(started_unix=started, absolute_deadline_unix=started+BUDGET_SECONDS,
                budget_seconds=BUDGET_SECONDS, final_reserve_seconds=FINAL_RESERVE_SECONDS,
                packet_sha256=receipt['packet_sha256'], anchor='first protected scientific pilot', automatic_extension=False)
            with (CACHE / 'budget.json').open('x', encoding='utf-8') as f:
                f.write(json.dumps(anchor, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
            with (CACHE / 'budget-anchor-sha256.txt').open('x', encoding='ascii') as marker:
                marker.write(digest(CACHE / 'budget.json') + '\n')
        end = budget()['absolute_deadline_unix'] - FINAL_RESERVE_SECONDS
        if stage == 'pilot':
            end = min(end, time.time() + PILOT_SECONDS)
        env = os.environ.copy()
        env['PYTHONUTF8'] = '1'
        env['TOKEN_WINDOW_SUPERVISED'] = receipt['packet_sha256']
        with (CACHE / (stage + '.log')).open('x', encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable,'-m','research.token_windows_experiment','_worker',
                '--stage',stage,'--device',device], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | 0x4)
            receipt.update(status='suspended_before_job_assignment', supervisor_pid=os.getpid(),
                child_pid=process.pid, created_suspended=True, scientific_hard_deadline_unix=end)
            save(CACHE / ('supervisor-' + stage + '.json'), receipt)
            receipt.update(job.assign_and_resume(process), status='running', supervisor_pid=os.getpid(),
                child_pid=process.pid, scientific_hard_deadline_unix=end)
            save(CACHE / ('supervisor-' + stage + '.json'), receipt)
            receipt.update(wait_owned(process, end))
            if receipt['status'] != 'exited' or receipt.get('returncode') != 0:
                record_stop(dict(reason=receipt['status'], returncode=receipt.get('returncode')))
                previous = read(STUDY/'result.json') if (STUDY/'result.json').exists() else {}
                previous.update(status='stopped_partial_scientific_result', complete=False,
                    limitation='Only flushed private predictions/receipts are available; no completed result')
                save(STUDY/'result.json',previous)
    except BaseException as e:
        receipt.update(status='launch_or_runtime_error', error_type=type(e).__name__, error=str(e))
        record_stop(dict(reason=receipt['status'], error_type=type(e).__name__))
        raise
    finally:
        if job is not None:
            cleanup_owned(job, process, receipt)
        else:
            receipt.update(cleanup_complete=process is None, job_created=False)
            save(CACHE / ('supervisor-' + stage + '.json'), receipt)
    return receipt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare','prepare_revision','supervise','_worker','finalize'])
    parser.add_argument('--stage', choices=['pilot','study'], default='pilot')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = parser.parse_args()
    if args.command == 'prepare':
        value = prepare()
    elif args.command == 'prepare_revision':
        value = prepare_revision()
    elif args.command == 'supervise':
        value = supervised(args.stage, args.device)
    elif args.command == 'finalize':
        value = finalize()
    else:
        if os.environ.get('TOKEN_WINDOW_SUPERVISED') != digest(CACHE / 'neutral-pre-review-packet.json'):
            raise RuntimeError('Worker requires protected supervisor')
        value = pilot(args.device) if args.stage == 'pilot' else study(args.device)
    print(json.dumps(value, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
