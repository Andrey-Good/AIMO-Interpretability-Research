"""One frozen inner-only adaptive round;3fold06 fits and at most1 refit."""
from pathlib import Path
from collections import Counter
import argparse
import importlib.util
import json
import hashlib
import os
import subprocess
import sys
import time
import numpy as np
import torch
from research.token_windows_candidate_config import complete_config, config_fingerprint, original_source_config
from research.token_windows_adaptive_predictor import fit, predict, scores
from research.token_windows_adaptive__support import (ROOT,CACHE,STUDY,INITIAL_ROOT,INITIAL_CACHE,FREEZE,FREEZE_SHA,
    BUDGET_SHA,MARKER_SHA,END,FINAL_RESERVE_SECONDS,JOB_SOURCE,JOB_SHA,read,digest,save,object_sha,code_hashes,
    budget,check_time,verify_initial_seal,snapshot,scope_forecast,require_resource_gate,require_gate,require_worker)

BASE_IDS=['length_metadata','output_windows_32','output_windows_8','output_windows_128']


def rows_for(data,families):
    families=set(families)
    return [r for r in data['rows'] if r['family_id'] in families]


def derive_schedule(records):
    epochs=max(1,int(np.median([r['best_epoch'] for r in records])))
    lr=[float(np.median([r['history'][min(e,len(r['history'])-1)]['lr'] for r in records])) for e in range(epochs)]
    return epochs,lr


def verify_existing_refit(data,outer,name):
    """Readonly provenance audit: accepted byte-sealed weights/scaler, exact train/seed/epoch/LR."""
    no=outer['fold']; stem=f'outer{no}-{name}-refit'
    path=INITIAL_CACHE/'fits'/(stem+'.json'); checkpoint_path=INITIAL_CACHE/'checkpoints'/(stem+'.pt')
    receipt=read(path); checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    train=rows_for(data,outer['train']+outer['validation'])
    source_config=read(CACHE/'reviewed-proposals'/f'fold-{no:02}'/'inner-only-input.json')
    candidate=next(c for c in source_config['candidates'] if c['config_name']==name)
    inners=[read(INITIAL_CACHE/'fits'/f'outer{no}-{name}-inner{k}.json') for k in (1,2,3)]
    for k,r in enumerate(inners):
        provided=candidate['inner_fits'][k]
        if digest(INITIAL_CACHE/'fits'/f'outer{no}-{name}-inner{k+1}.json')!=provided['source_receipt_sha256']:
            raise RuntimeError('Ownfold inner receipt provenance mismatch')
        if r['status']!='complete' or r['seed']!=42 or r['config']!=original_source_config(complete_config(dict(name=name,width=receipt['config']['width']))):
            raise RuntimeError('Initial inner training method mismatch')
    epochs,lr=derive_schedule(inners)
    if (receipt['status']!='complete' or receipt['config']!=dict(name=name,width=receipt['config']['width'])
        or receipt['fitted_case_ids']!=[r['case_id'] for r in train]
        or set(receipt['train_families'])!=set(outer['train']+outer['validation'])
        or receipt['validation_families'] or receipt['seed']!=4200+no or receipt['batch_cases']!=8
        or len(receipt['history'])!=epochs or receipt['best_epoch']!=epochs
        or [h['lr'] for h in receipt['history']]!=lr or checkpoint['receipt']!=receipt
        or checkpoint['fitted_families']!=receipt['train_families']):
        raise RuntimeError('Exact initial refit reuse contract failed')
    width=2 if name=='length_metadata' else 3
    if len(checkpoint['scaler_mean'])!=width or len(checkpoint['scaler_std'])!=width or not np.isfinite(checkpoint['scaler_mean']).all() or not np.isfinite(checkpoint['scaler_std']).all():
        raise RuntimeError('Initial scaler invalid')
    weights=[dict(key=k,shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()) for k,v in sorted(checkpoint['state'].items())]
    return dict(outer_fold=no,candidate=name,original_source_config=receipt['config'],
        original_training_source_hashes=read(INITIAL_ROOT/'experiments/token-windows-v1/accepted-result.json')['unchanged_source_code_hashes'],
        source_fit_receipt_sha256=digest(path),source_checkpoint_sha256=digest(checkpoint_path),source_weights=weights,
        train_case_ids_sha256=object_sha(receipt['fitted_case_ids']),train_families_sha256=object_sha(receipt['train_families']),
        scaler_mean_sha256=hashlib.sha256(np.asarray(checkpoint['scaler_mean']).tobytes()).hexdigest(),
        scaler_std_sha256=hashlib.sha256(np.asarray(checkpoint['scaler_std']).tobytes()).hexdigest(),
        train_only_scaler_verified_by_accepted_POST=True,no_new_scaler_recalculation=True,
        seed=receipt['seed'],epochs=epochs,lr_plan=lr,checkpoint_inference_replayed=False)


def prepare():
    if (CACHE/'neutral-pre-review-packet.json').exists():
        raise RuntimeError('Preparation already frozen; no overwrite/reproposal')
    CACHE.mkdir(parents=True,exist_ok=True); STUDY.mkdir(parents=True,exist_ok=True)
    inherited=budget()
    post=read(INITIAL_CACHE/'independent-post-review-receipt.json')
    if digest(INITIAL_CACHE/'independent-post-review-receipt.json')!='810adabfb45cf6e447c5fd58d450b4ae409a877ff30647e4cd789968741f5b7d':
        raise RuntimeError('Initial accepted POST receipt changed')
    sealed=[]
    for name,sha in post['artifact_hashes'].items():
        if name.startswith('research') or name.startswith('.runtime'):
            path=(INITIAL_ROOT/name).resolve()
            if not path.is_relative_to(INITIAL_ROOT.resolve()) or digest(path)!=sha:
                raise RuntimeError('Initial accepted artifact SHA mismatch')
            sealed.append(dict(path=str(path),sha256=sha))
    for name,sha in (('experiments/token-windows-v1/result.json',post['result_sha256']),
                     ('.runtime/token-windows-v1/budget.json',BUDGET_SHA),('.runtime/token-windows-v1/budget-anchor-sha256.txt',MARKER_SHA),
                     ('.runtime/token-windows-v1/independent-post-review-receipt.json',digest(INITIAL_CACHE/'independent-post-review-receipt.json'))):
        path=INITIAL_ROOT/name
        if digest(path)!=sha: raise RuntimeError('Initial immutable primary artifact mismatch')
        sealed.append(dict(path=str(path),sha256=sha))
    for name,sha in post['source_code_hashes'].items():
        if digest(ROOT/name)!=sha: raise RuntimeError('Readonly initial feature/source import bytes differ')
        sealed.append(dict(path=str(ROOT/name),sha256=sha))
    save(CACHE/'initial-readonly-seal.json',dict(files=sealed,initial_result_sha256=post['result_sha256']))
    data=snapshot()
    cache_index={r['case_id']:r for r in read(INITIAL_CACHE/'preparation-receipt.json')['source_checks']}
    save(CACHE/'cache-sha-index.json',cache_index)
    reviews=[]; frozen=[]; audits=[]; planned={}
    for outer in data['folds']:
        no=outer['fold']; folder=CACHE/'reviewed-proposals'/f'fold-{no:02}'
        for path in sorted(folder.glob('*')):
            reviews.append(dict(path=str(path),sha256=digest(path)))
        proposal=read(folder/'proposed-config.json'); proposer=read(folder/'fresh-proposer.json'); critic=read(folder/'fresh-critic.json')
        if not critic['verdict'].startswith('APPROVE'):
            raise RuntimeError('Every frozen hypothesis requires different fresh critic approval')
        own=read(folder/'inner-only-input.json')
        baseline=min(own['candidates'],key=lambda x:(x['pooled_inner_family_metrics']['logloss'],x['config_name']))
        base_id=baseline['config_name']; base=complete_config(dict(name=base_id,width=next(x for x in baseline['inner_fits'])['config']['width']))
        action='NEW_CONCEPTUAL_CONFIG' if no==6 else 'KEEP'
        if no==6:
            if proposal['action']!=action or proposal['keep_base_id']!=base_id:
                raise RuntimeError('Only approved fold06 conceptual candidate versus strongest base')
            candidate=complete_config(proposal['new_config'])
            if candidate!=complete_config(dict(name='autoresearch_output_a2407a537bee567b',width=32,hidden_size=8,learning_rate=.001,weight_decay=.01)):
                raise RuntimeError('Changed candidate differs from frozen exact hypothesis')
        else:
            provided=(proposal.get('keep_base_id') or proposal.get('base_config',{}).get('name') or proposal.get('name')
                      or proposer.get('keep_base_id') or proposer.get('base_id'))
            if provided!=base_id: raise RuntimeError('KEEP must equal strongest own-inner existing base')
            candidate=None
        entry=dict(outer_fold=no,action=action,strongest_base_id=base_id,strongest_base_config=base,
            strongest_base_inner_LL=baseline['pooled_inner_family_metrics']['logloss'],new_config=candidate,
            new_config_sha256=config_fingerprint(candidate) if candidate else None,
            proposal_sha256=digest(folder/'proposed-config.json'),proposer_sha256=digest(folder/'fresh-proposer.json'),
            critic_sha256=digest(folder/'fresh-critic.json'),inner_only_input_sha256=digest(folder/'inner-only-input.json'))
        frozen.append(entry)
        for name in BASE_IDS:
            audits.append(verify_existing_refit(data,outer,name))
        if no==6:
            for k in (1,2,3):
                old=read(INITIAL_CACHE/'fits'/f'outer6-output_windows_32-inner{k}.json')
                tr=rows_for(data,old['train_families']); va=rows_for(data,old['validation_families'])
                if [r['case_id'] for r in tr]!=old['fitted_case_ids'] or set(old['train_families'])&set(old['validation_families']) or not set(old['train_families']+old['validation_families'])==set(outer['train']+outer['validation']):
                    raise RuntimeError('Exact original fold06 inner split/order mismatch')
                planned[f'outer6-new-inner{k}.json']=dict(config=candidate,seed=42,train_case_ids=[r['case_id'] for r in tr],
                    validation_case_ids=[r['case_id'] for r in va],train_rows_sha256=object_sha(tr),validation_rows_sha256=object_sha(va))
            tr=rows_for(data,outer['train']+outer['validation'])
            planned['outer6-new-refit.json']=dict(config=candidate,seed=4206,train_case_ids=[r['case_id'] for r in tr],validation_case_ids=[],
                train_rows_sha256=object_sha(tr),validation_rows_sha256=object_sha([]))
    save(CACHE/'review-seal.json',dict(files=reviews))
    save(CACHE/'frozen-hypotheses.json',dict(folds=frozen,all10_frozen_before_training=True,
        baseline_candidate_policy=BASE_IDS,changed_fold_count=1,maximum_hypotheses_perfold=1,strict_LL_improvement=1e-4))
    save(CACHE/'planned-new-fits.json',planned)
    save(CACHE/'initial-refit-reuse-audit.json',dict(entries=audits,no_inference_performed=True))
    timing=[]
    for path in sorted((INITIAL_CACHE/'fits').glob('*.json')):
        r=read(path)
        if not r['config']['name'].startswith('output_windows'): continue
        dt=np.diff([0]+[h['seconds'] for h in r['history']]); cases=len(r['fitted_case_ids'])
        timing.append(dict(receipt_sha256=digest(path),train_cases=cases,maximum_epoch_seconds=float(max(dt)),median_epoch_seconds=float(np.median(dt))))
    save(CACHE/'timing-only-source.json',dict(records=timing,planned_training_case_counts=[len(x['train_case_ids']) for x in planned.values()],
        max_epoch_seconds_per_case=max(x['maximum_epoch_seconds']/x['train_cases'] for x in timing),
        max_median_epoch_seconds_per_case=max(x['median_epoch_seconds']/x['train_cases'] for x in timing),quality_used=False))
    forecast=scope_forecast(); now=time.time()
    save(CACHE/'resource-forecast.json',dict(forecast=forecast,prepared_unix=now,
        current_remaining_scientific_seconds=END-FINAL_RESERVE_SECONDS-now,
        feasible_at_preparation=forecast['conservative_scientific_seconds']<=END-FINAL_RESERVE_SECONDS-now))
    save(STUDY/'result.json',dict(status='prepared_awaiting_new_independent_PRE',experiment_id='token-windows-adaptive-v1',
        new_fits=0,original_budget_inherited=True,no_reanchor=True))
    packet=dict(experiment_id='token-windows-adaptive-v1',goal='One frozen inner-only adaptive round with strongest4-base comparator',
        code_hashes=code_hashes(),method_plan_sha256=digest(STUDY/'PLAN_RU.md'),input_freeze_path=str(FREEZE),input_freeze_sha256=digest(FREEZE),
        frozen_hypotheses_path=str(CACHE/'frozen-hypotheses.json'),frozen_hypotheses_sha256=digest(CACHE/'frozen-hypotheses.json'),
        planned_new_fits_sha256=digest(CACHE/'planned-new-fits.json'),review_seal_sha256=digest(CACHE/'review-seal.json'),
        initial_readonly_seal_sha256=digest(CACHE/'initial-readonly-seal.json'),cache_sha_index_sha256=digest(CACHE/'cache-sha-index.json'),
        resource_forecast_sha256=digest(CACHE/'resource-forecast.json'),timing_only_source_sha256=digest(CACHE/'timing-only-source.json'),
        initial_refit_reuse_audit_sha256=digest(CACHE/'initial-refit-reuse-audit.json'),external_job_source_sha256=JOB_SHA,
        original_budget=inherited,original_budget_sha256=BUDGET_SHA,original_budget_marker_sha256=MARKER_SHA,
        maximum_new_inner_fits=3,maximum_new_refits=1,maximum_new_fits=4,max_epochs=160,forecast=forecast,
        baseline_policy='Pooled ownfold innerfamilyLL best of4 existing candidates; same policy all10 folds; deterministic name tie break',
        new_acceptance='Fold06 candidate must improve strongest baseline pooledinnerLL STRICTLY by more than1e-4',
        outer_policy='Freeze all10 winner configs/epochs/LR/source provenance BEFORE any refit/outerprobability reuse or new outer inference',
        reuse_policy='Exact accepted artifacts, original training-source hashes separate from current wrapper, no old-baseline refit/inference',
        metric_policy='72family ACC/BA primary;LL/AUC;2000fixedOOF family bootstrap and paired differences versus frozen4-base selection policy',
        limitations=['Previously examined cohort','Root/preparer already exposed to initial outer outcomes; isolated proposers do not erase history',
            'Exploratory adaptive continuation; conditional fixedOOF CI, no retraining/CV/seed/multiplicity certainty',
            'One changedfold provides limited evidence; no new matched whole endpoint or causal/window-augmentation claim'],
        required_new_PRE_receipt=dict(packet_sha256='THIS_PACKET_SHA',verdict='READY or APPROVE with limits',model='GPT-6.1 Sol',history='fork_none'),
        current_GPU_authorization=False,current_scientific_acceptance=False)
    save(CACHE/'neutral-pre-review-packet.json',packet)
    return dict(packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),forecast=forecast)


def persist_checkpoint(path,model,scale,receipt):
    if path.exists(): raise RuntimeError('No checkpoint replay/overwrite')
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},scaler_mean=scale.mean,scaler_std=scale.std,
        fitted_families=scale.fitted_families,receipt=receipt,config=receipt['config'],training_contract=receipt['training_contract']),path)


def choose_winner(baseline_LL,new_LL):
    return baseline_LL-new_LL>1e-4


def freeze_all_winners(winners):
    """Publish marker before final JSON so supervisor never observes an unbound freeze."""
    final=CACHE/'frozen-winners.json';pending=CACHE/'pending-winners.json';marker=CACHE/'winner-sha256.txt'
    if final.exists() or pending.exists() or marker.exists():
        raise RuntimeError('Winner freeze already attempted; no overwrite/retry')
    save(pending,dict(folds=winners,all10_frozen_before_any_outer_probability_use=True,frozen_unix=time.time()))
    with marker.open('x',encoding='ascii') as f:
        f.write(digest(pending)+'\n')
        f.flush()
        os.fsync(f.fileno())
    pending.replace(final)


def study(device):
    require_worker(); require_resource_gate(); data=snapshot()
    if (CACHE/'frozen-winners.json').exists() or list((CACHE/'fits').glob('*.json')):
        raise RuntimeError('Adaptive stage already attempted; no replay/retry')
    folds=read(CACHE/'frozen-hypotheses.json')['folds']; plans=read(CACHE/'planned-new-fits.json')
    candidate=next(p for p in folds if p['outer_fold']==6)['new_config']
    receipts=[]; inner=[]
    for k in (1,2,3):
        key=f'outer6-new-inner{k}.json'; plan=plans[key]
        tr=[r for r in data['rows'] if r['case_id'] in set(plan['train_case_ids'])]
        va=[r for r in data['rows'] if r['case_id'] in set(plan['validation_case_ids'])]
        model,scale,receipt=fit(tr,va,candidate,device,CACHE/'fits'/key)
        receipts.append(receipt); persist_checkpoint(CACHE/'checkpoints'/f'outer6-new-inner{k}.pt',model,scale,receipt)
        probabilities=predict(model,scale,va,candidate,device)
        records=[dict(case_id=r['case_id'],family_id=r['family_id'],label=int(r['historical_robust']=='True'),outer_fold=6,inner_fold=k,probability=float(p)) for r,p in zip(va,probabilities)]
        save(CACHE/'inner-predictions'/f'outer6-new-inner{k}.json',records);inner+=records
        del model
    new_metric,_,_,_=scores([dict(family_id=r['family_id'],historical_robust='True' if r['label'] else 'False') for r in inner],[r['probability'] for r in inner])
    epochs,lr=derive_schedule(receipts); winners=[]
    for plan in folds:
        new=plan['outer_fold']==6 and choose_winner(plan['strongest_base_inner_LL'],new_metric['logloss'])
        selected=candidate if new else plan['strongest_base_config']
        audit=next(x for x in read(CACHE/'initial-refit-reuse-audit.json')['entries'] if x['outer_fold']==plan['outer_fold'] and x['candidate']==plan['strongest_base_id'])
        winners.append(dict(outer_fold=plan['outer_fold'],selected_config=selected,new_candidate_selected=new,
            baseline_config=plan['strongest_base_config'],baseline_inner_LL=plan['strongest_base_inner_LL'],
            new_inner_metrics=new_metric if plan['outer_fold']==6 else None,strict_improvement_threshold=1e-4,
            refit_epochs=epochs if new else audit['epochs'],refit_lr_plan=lr if new else audit['lr_plan'],
            original_reuse_provenance=audit,new_inner_receipts=[digest(CACHE/'fits'/f'outer6-new-inner{k}.json') for k in (1,2,3)] if new else []))
    freeze_all_winners(winners)
    check_time(); verify_initial_seal()
    original=read(INITIAL_CACHE/'oof.json'); oof=[]; reuse=[]
    for outer in data['folds']:
        no=outer['fold']; winner=next(w for w in winners if w['outer_fold']==no)
        base=[r for r in original if r['outer_fold']==no and r['model']==winner['baseline_config']['name']]
        test=rows_for(data,outer['test'])
        if {r['case_id'] for r in base}!={r['case_id'] for r in test} or any(r['family_id'] not in outer['test'] or r['label']!=data['family_labels'][r['family_id']] for r in base):
            raise RuntimeError('Exact original outer prediction coverage/provenance mismatch')
        oof += [dict(r,model='four_base_inner_selected') for r in base]
        if winner['new_candidate_selected']:
            tr=rows_for(data,outer['train']+outer['validation'])
            model,scale,receipt=fit(tr,[],candidate,device,CACHE/'fits'/'outer6-new-refit.json',fixed_epochs=winner['refit_epochs'],seed=4206,lr_plan=winner['refit_lr_plan'])
            persist_checkpoint(CACHE/'checkpoints'/'outer6-new-refit.pt',model,scale,receipt)
            probability=predict(model,scale,test,candidate,device)
            oof += [dict(model='adaptive_inner_selected',outer_fold=no,case_id=r['case_id'],family_id=r['family_id'],label=int(r['historical_robust']=='True'),probability=float(p)) for r,p in zip(test,probability)]
            del model
        else:
            verify_existing_refit(data,outer,winner['selected_config']['name'])
            oof += [dict(r,model='adaptive_inner_selected') for r in base]
            reuse.append(dict(outer_fold=no,source_model=winner['selected_config']['name'],source_original_OOF_sha256=digest(INITIAL_CACHE/'oof.json'),
                source_fold_probability_rows_sha256=object_sha(base),original_training_provenance=winner['original_reuse_provenance'],
                current_wrapper_source_hashes=code_hashes(),new_training=False,new_inference=False,all_winners_frozen_before_reuse=True))
        save(CACHE/'oof.json',oof); save(CACHE/'exact-reuse-receipt.json',dict(folds=reuse))
    return finalize()


def finalize():
    require_worker();records=read(CACHE/'oof.json');data=snapshot();arrays={};metrics={}
    for name in ('four_base_inner_selected','adaptive_inner_selected'):
        rs=[r for r in records if r['model']==name]
        if len(rs)!=426 or len({r['case_id'] for r in rs})!=426: raise RuntimeError('Incomplete adaptive coverage')
        m,ids,y,p=scores([dict(family_id=r['family_id'],historical_robust='True' if r['label'] else 'False') for r in rs],[r['probability'] for r in rs])
        ce=-(y*np.log(np.clip(p,1e-7,1-1e-7))+(1-y)*np.log(np.clip(1-p,1e-7,1-1e-7)))
        rng=np.random.default_rng(4206);boot=[]
        for _ in range(2000):
            ix=np.r_[rng.choice(np.flatnonzero(y==0),36),rng.choice(np.flatnonzero(y==1),36)]
            boot.append([float(np.mean((p[ix]>=.5)==y[ix])),float(ce[ix].mean())])
        ci=np.quantile(boot,[.025,.975],axis=0);m.update(fixed_OOF_family_accuracy_CI95=ci[:,0].tolist(),fixed_OOF_family_BA_CI95=ci[:,0].tolist(),fixed_OOF_family_logloss_CI95=ci[:,1].tolist())
        metrics[name]=m;arrays[name]=(ids,y,p,ce)
    ids,y,p,ce=arrays['adaptive_inner_selected'];bids,by,bp,bce=arrays['four_base_inner_selected']
    if ids!=bids or not np.array_equal(y,by): raise RuntimeError('Paired family mismatch')
    da=((p>=.5)==y).astype(float)-((bp>=.5)==y).astype(float);dl=bce-ce;rng=np.random.default_rng(4206);boot=[]
    for _ in range(2000):
        ix=np.r_[rng.choice(np.flatnonzero(y==0),36),rng.choice(np.flatnonzero(y==1),36)];boot.append([float(da[ix].mean()),float(dl[ix].mean())])
    ci=np.quantile(boot,[.025,.975],axis=0)
    fits=[read(path) for path in (CACHE/'fits').glob('*.json')]
    if not 3<=len(fits)<=4 or any(r['status']!='complete' for r in fits): raise RuntimeError('Adaptive fit ceiling/completion mismatch')
    result=dict(experiment_id='token-windows-adaptive-v1',status='completed_awaiting_new_independent_POST',cases=426,families=72,
        new_fits=len(fits),new_inner_fits=3,new_refits=len(fits)-3,metrics=metrics,
        paired_vs_frozen_four_base_policy=dict(accuracy_gain=float(da.mean()),logloss_reduction=float(dl.mean()),
            fixed_OOF_accuracy_gain_CI95=ci[:,0].tolist(),fixed_OOF_logloss_reduction_CI95=ci[:,1].tolist()),
        stop_reasons=dict(Counter(r['stop_reason'] for r in fits)),code_hashes=code_hashes(),input_freeze_sha256=FREEZE_SHA,
        original_budget_sha256=BUDGET_SHA,original_deadline_unix=END,final_reserve_seconds=3600,
        frozen_winners_sha256=digest(CACHE/'frozen-winners.json'),private_oof_sha256=digest(CACHE/'oof.json'),
        original_initial_result_unchanged=True,old_baselines_not_refit_or_inferenced=True,
        limitations=read(CACHE/'neutral-pre-review-packet.json')['limitations'])
    save(STUDY/'result.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','supervise','_worker']);parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=parser.parse_args()
    value=prepare() if args.command=='prepare' else supervised('adaptive',args.device) if args.command=='supervise' else study(args.device)
    print(json.dumps(value,indent=2,ensure_ascii=False))

def wait_owned(process, deadline):
    """Only observe the owned child; cleanup performs termination on any stop."""
    while True:
        if (CACHE / 'STOP').exists() or (INITIAL_CACHE / 'STOP').exists():
            return dict(status='stop_requested', finished_unix=time.time())
        try:
            check_time()
        except Exception as error:
            return dict(status='runtime_guard_failed', error_type=type(error).__name__, error=str(error), finished_unix=time.time())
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


def supervised(stage,device):
    if stage!='adaptive': raise RuntimeError('No initial pilot/study entry or new budget anchor')
    require_gate(); admission=require_resource_gate()
    if (CACHE/'supervisor-adaptive.json').exists(): raise RuntimeError('Owned stage already attempted; no duplicate/retry')
    save(CACHE/'resource-admission-receipt.json',admission)
    spec=importlib.util.spec_from_file_location('adaptive_owned_job_helpers',JOB_SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    job=None;process=None
    receipt=dict(stage=stage,status='preparing',packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),
        original_budget_sha256=BUDGET_SHA,no_budget_reanchor=True)
    try:
        job=module.WindowsTrainingJob()
        env=os.environ.copy();env['PYTHONUTF8']='1';env['TOKEN_WINDOW_ADAPTIVE_SUPERVISED']=receipt['packet_sha256']
        with (CACHE/'adaptive.log').open('x',encoding='utf-8') as log:
            process=subprocess.Popen([sys.executable,'-m','research.token_windows_adaptive_experiment','_worker','--device',device],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            receipt.update(status='suspended_before_job_assignment',supervisor_pid=os.getpid(),child_pid=process.pid,
                created_suspended=True,scientific_hard_deadline_unix=END-FINAL_RESERVE_SECONDS)
            save(CACHE/'supervisor-adaptive.json',receipt)
            receipt.update(job.assign_and_resume(process),status='running')
            save(CACHE/'supervisor-adaptive.json',receipt)
            receipt.update(wait_owned(process,END-FINAL_RESERVE_SECONDS))
            if receipt['status']!='exited' or receipt.get('returncode')!=0:
                record_stop(dict(reason=receipt['status'],returncode=receipt.get('returncode')))
                previous=read(STUDY/'result.json') if (STUDY/'result.json').exists() else {}
                previous.update(status='stopped_partial_scientific_result',complete=False,
                    limitation='Only flushed new-stage artifacts; no completed uniform adaptive result')
                save(STUDY/'result.json',previous)
    except BaseException as error:
        receipt.update(status='launch_or_runtime_error',error_type=type(error).__name__,error=str(error))
        record_stop(dict(reason=receipt['status'],error_type=type(error).__name__))
        raise
    finally:
        if job is not None: cleanup_owned(job,process,receipt)
        else:
            receipt.update(cleanup_complete=process is None,job_created=False)
            save(CACHE/'supervisor-adaptive.json',receipt)
    return receipt


if __name__=='__main__':
    main()

