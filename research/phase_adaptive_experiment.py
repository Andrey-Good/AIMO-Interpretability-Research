"""Exactly ten frozen adaptive hypotheses, isolated new attempts and uniform choices."""
from __future__ import annotations
import argparse,ast,copy,hashlib,time
import numpy as np
from research.phase_adaptive_support import (CACHE,DATA_CACHE,REFERENCE,FREEZE,STUDY,ROOT,BUDGET_POLICY,Limit,
 anchor_budget,canonical,code_hashes,digest,read,require_gate,save,snapshot,supervised,verify_reference)
from research.phase_adaptive_features import View
from research.phase_adaptive_predictor import (cached_fit,family_points,inner_splits,metrics,predict_checkpoint,
 derive_refit_schedule,refit_epoch_count)
def indices_for(rows,families):return [i for i,r in enumerate(rows) if r['family_id'] in set(families)]
def evaluate_candidate(rows,fold,cfg,device,limit,stage='fixed_inner'):
    if cfg['architecture']=='logistic' and 'C' not in cfg:
        records=[evaluate_candidate(rows,fold,dict(cfg,C=c),device,limit,stage+'_baseline_C') for c in (.1,1,10)]
        selected=copy.deepcopy(min(records,key=lambda r:r['pooled_inner_family_metrics']['logloss']))
        selected['baseline_C_search']=records
        return selected
    tr=indices_for(rows,fold['train']+fold['validation']);view=View(rows,cfg);parts=[];diag=[];fits=[]
    for inner,(a,b) in enumerate(inner_splits(rows,tr),1):
        p,h,key=cached_fit(view,a,b,cfg,device,limit,dict(stage=stage,outer_fold=fold['fold'],inner_fold=inner),seed=42+inner)
        parts.extend(dict(case_id=rows[i]['case_id'],family_id=rows[i]['family_id'],label=int(rows[i]['historical_robust']=='True'),probability=float(v),inner_fold=inner) for i,v in zip(b,p))
        diag.append(h);fits.append(key)
    ordered={r['case_id']:r for r in parts};selected=[rows[i] for i in tr];p=[ordered[r['case_id']]['probability'] for r in selected]
    ids,y,pp=family_points(selected,p)
    return dict(config=cfg,pooled_inner_family_metrics=metrics(y,pp),inner_oof=parts,diagnostics=diag,attempt_ids=fits,
                refit_epochs=refit_epoch_count(diag) if cfg['architecture']!='logistic' else 0)

def effective_config(cfg,refit=False):
    """Actual model/optimizer inputs; omit fields that the implementation ignores."""
    if cfg['architecture']=='logistic':
        if cfg['group']!='counts':raise ValueError('Logistic needs count covariates')
        return dict(architecture='logistic',covariates=cfg['covariates'],C=cfg.get('C',1))
    group=cfg['group'];kind=cfg['architecture'];blocks=cfg.get('blocks',list(range(36)))
    if group=='counts':
        width=1;features=dict(group=group,zero_sequence_length=len(blocks) if kind=='gru' else 1)
    else:
        phases=cfg.get('phases',list(range(4)))
        width={'geometry':13,'h':4096,'joint':4109}[group]*len(phases)*(1 if cfg['stats'] in ('mean','variance','m2') else 2)
        features=dict(group=group,statistics=cfg['stats'],phases=phases,blocks=blocks)
    cap=cfg.get('compression',32)
    result=dict(architecture=kind,features=features,covariates=cfg['covariates'],
        projection_width=min(width,cap),learned_projection=width>cap,
        hidden=cfg.get('hidden',16),dropout=cfg.get('dropout',.1),weight_decay=cfg.get('weight_decay',.01))
    if not refit:
        result.update(lr=cfg.get('lr',.001),min_epochs=cfg.get('min_epochs',80),
            max_epochs=cfg.get('max_epochs',400),patience=cfg.get('patience',50))
    # Outer refit has an explicit target and LR replay; diagnostic bounds and
    # initial optimizer LR do not affect its updates. They remain in inner keys.
    return result

def adaptive_preflight(base,cfg,records):
    key=canonical(effective_config(cfg))
    if key==canonical(effective_config(base)):raise ValueError('Adaptive coordinate is an effective no-op')
    if any(key==canonical(effective_config(r['config'])) for r in records):
        raise ValueError('Adaptive candidate duplicates a completed own-fold fit')
    return effective_config(cfg)

def adaptive_keep(new_loss,base_loss):return new_loss<base_loss-1e-4

def round_candidates(fixed,proposed,continuation=None):
    out=list(fixed)
    if continuation is not None:out.append(continuation)
    if proposed['round_decision']=='keep':out.append(proposed)
    return out

def refit_equivalent(wanted,prior):
    return (canonical(effective_config(wanted['config'],refit=True))==canonical(effective_config(prior['config'],refit=True))
        and wanted['refit_epochs']==prior['refit_epochs']
        and canonical(wanted['refit_lr_schedule'])==canonical(prior['refit_lr_schedule']))

def reused_prediction_rows(wanted,prior,predictions,expected,fold,source_name,target_name):
    """Copy frozen inference after selection; never score or use it to select."""
    if not refit_equivalent(wanted,prior):raise ValueError('Frozen refit config/epochs/LR mismatch')
    byid={r['case_id']:r for r in predictions}
    if len(byid)!=len(predictions) or set(byid)!={r['case_id'] for r in expected}:
        raise ValueError('Frozen prediction membership mismatch')
    out=[]
    for row in expected:
        p=byid[row['case_id']]
        if (p['outer_fold']!=fold or p['model']!=source_name or p['family_id']!=row['family_id']
            or p['label']!=int(row['historical_robust']=='True')
            or not np.isfinite(p['probability']) or not 0<=p['probability']<=1 or not p.get('attempt_id')):
            raise ValueError('Frozen prediction identity/value mismatch')
        out.append(dict(p,model=target_name))
    return out

def family_logloss(y,p):
    from sklearn.metrics import log_loss
    return float(log_loss(y,p,labels=[0,1]))

def math_signature(root,adaptive):
    """AST equality proves the copied model/transforms/optimizer remain unchanged."""
    prefix='phase_adaptive_' if adaptive else 'phase_summary_'
    out={}
    for kind in ('features','predictor'):
        tree=ast.parse((root/'research'/(prefix+kind+'.py')).read_text(encoding='utf-8'))
        nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
               and (kind=='predictor' or n.name=='View')]
        out[kind]={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in nodes}
    for name in ('length_removed_predictor','geometry_gru_support'):
        tree=ast.parse((root/'research'/(name+'.py')).read_text(encoding='utf-8'))
        out[name]=hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()
    return out

def assert_math_equivalent():
    proof=read(CACHE/'training-math-proof.json')
    old=math_signature(REFERENCE,False);new=math_signature(ROOT,True)
    if old!=new or proof['original_signature']!=old or proof['continuation_signature']!=new:
        raise RuntimeError('Model/feature/optimizer arithmetic changed; old prediction reuse denied')

def proposal_manifest():return read(CACHE/'frozen-proposals.json')

def own_records(number):
    own=DATA_CACHE/'folds'/str(number)
    freeze=read(DATA_CACHE/'fixed-endpoint-set-freeze.json')
    return [read(own/'endpoint-inner'/(name+'.json')) for name in freeze['complete_endpoint_names']]

def validate_frozen_proposal(number):
    item=next(x for x in proposal_manifest()['folds'] if x['fold']==number)
    folder=CACHE/'folds'/str(number)
    for name,sha in item['copied_files_sha256'].items():
        if digest(folder/name)!=sha:raise RuntimeError('Frozen hypothesis/review/ownpacket modified')
    cfg=read(folder/'proposed-config.json');records=own_records(number)
    continuation=read(DATA_CACHE/'folds'/str(number)/'continuation-inner-result.json')
    base=next(r for r in records+[continuation] if r['config']['name']==item['base_name'])
    adaptive_preflight(base['config'],cfg,records+[continuation])
    changed=[k for k in set(cfg)|set(base['config']) if k!='name' and cfg.get(k)!=base['config'].get(k)]
    if changed!=item['changed_coordinates'] or len(changed)!=1:raise RuntimeError('Saved single move changed')
    return item,cfg,base,records,continuation

def adaptive(number,device,limit):
    item,cfg,base,_,_=validate_frozen_proposal(number)
    folder=CACHE/'folds'/str(number)
    path=folder/'adaptive-inner-result.json'
    if path.exists():
        result=read(path)
        if result['config']!=cfg:raise RuntimeError('Completed own result differs; no overwrite')
        return result
    d=snapshot()
    result=evaluate_candidate(d['rows'],d['folds'][number-1],cfg,device,limit,'adaptive_inner')
    result['round_decision']='keep' if adaptive_keep(result['pooled_inner_family_metrics']['logloss'],base['pooled_inner_family_metrics']['logloss']) else 'discard'
    result['round_base_name']=item['base_name']
    result['config_sha256']=item['copied_files_sha256']['proposed-config.json']
    save(path,result);return result

def fixed_prediction_reuse(rows,fold,wanted,target_name):
    locked=read(CACHE/'algorithm-selection-freeze.json')
    if len(locked)!=10 or {x['fold'] for x in locked}!=set(range(1,11)):
        raise ValueError('All10 algorithm choices must freeze before outer inference')
    ownlock=next(x['record'] for x in locked if x['fold']==fold['fold'])
    if not refit_equivalent(wanted,ownlock):raise ValueError('Own frozen selection differs')
    assert_math_equivalent();verify_reference(False)
    freeze=read(DATA_CACHE/'fixed-endpoint-set-freeze.json');oldhash=freeze['fixed_training_code_hashes']
    number=fold['fold'];tr=indices_for(rows,fold['train']+fold['validation']);te=indices_for(rows,fold['test'])
    for source in freeze['complete_endpoint_names']:
        prior=read(DATA_CACHE/'folds'/str(number)/'endpoint-inner'/(source+'.json'))
        matches=refit_equivalent(wanted,prior)
        if source==wanted['config']['name'] and not matches:raise ValueError('Fixed winner refit changed; cannot repeat it')
        if not matches:continue
        folder=DATA_CACHE/'sealed-outer'/source;receipt=read(folder/'receipt.json');path=folder/'private-predictions.json'
        if receipt['predictions_sha256']!=digest(path):raise ValueError('Accepted inference bytes changed')
        predictions=[r for r in read(path) if r['outer_fold']==number]
        keys={r['attempt_id'] for r in predictions}
        if len(keys)!=1:raise ValueError('One source refit per fold required')
        attempt_id=next(iter(keys));fit=read(DATA_CACHE/'fits'/attempt_id/'receipt.json');identity=fit['identity']
        if (fit['status']!='completed' or identity['code_hashes']!=oldhash
            or identity['context']!=dict(stage='outer_refit',outer_fold=number) or identity['seed']!=42
            or identity['train_case_ids']!=[rows[i]['case_id'] for i in tr] or identity['validation_case_ids']
            or identity['input_freeze_sha256']!=digest(FREEZE)
            or identity['preparation_receipt_sha256']!=digest(DATA_CACHE/'preparation-receipt.json')
            or canonical(effective_config(identity['config'],refit=True))!=canonical(effective_config(prior['config'],refit=True))
            or identity['target_epochs']!=(prior['refit_epochs'] or None)
            or canonical(identity['refit_schedule'])!=canonical(prior['refit_lr_schedule'])):
            raise ValueError('Accepted source config/schedule/seed/data provenance mismatch')
        copied=reused_prediction_rows(wanted,prior,predictions,[rows[i] for i in te],number,source,target_name)
        return copied,dict(source_endpoint=source,source_attempt_id=attempt_id,outer_fold=number,
            source_packet_sha256=freeze['fixed_training_packet_sha256'],source_predictions_sha256=digest(path),
            source_code_hashes=oldhash,identical_probabilities=True,math_equivalence_sha256=digest(CACHE/'training-math-proof.json'))
    return None

def run_algorithm(device,limit):
    d=snapshot();rows=d['rows'];name='saved10_foldlocal_adaptive_algorithm';locked=[]
    # This loop never reads outer predictions or metrics, even though the earlier
    # result has been reported; proposals and selection rule are already frozen.
    for fold in d['folds']:
        number=fold['fold'];_,_,_,fixed,continuation=validate_frozen_proposal(number)
        proposed=read(CACHE/'folds'/str(number)/'adaptive-inner-result.json')
        records=round_candidates(fixed,proposed,continuation)
        winner=copy.deepcopy(min(records,key=lambda r:r['pooled_inner_family_metrics']['logloss']))
        winner['refit_lr_schedule']=derive_refit_schedule(winner['diagnostics'],winner['refit_epochs']) if winner['refit_epochs'] else None
        locked.append(dict(fold=number,record=winner))
    path=CACHE/'algorithm-selection-freeze.json'
    if path.exists():
        if canonical(read(path))!=canonical(locked):raise RuntimeError('Existing ALL10 choices changed')
    else:save(path,locked)
    predictions=[];reuse=[];new=[]
    for item in locked:
        fold=d['folds'][item['fold']-1];record=item['record'];cfg=record['config']
        prior=fixed_prediction_reuse(rows,fold,record,name)
        if prior is not None:
            copied,proof=prior;predictions.extend(copied);reuse.append(proof);continue
        view=View(rows,cfg);tr=indices_for(rows,fold['train']+fold['validation']);te=indices_for(rows,fold['test'])
        _,diag,key=cached_fit(view,tr,[],cfg,device,limit,dict(stage='outer_refit',outer_fold=fold['fold']),
            target_epochs=record['refit_epochs'] or None,refit_schedule=record['refit_lr_schedule'])
        p=predict_checkpoint(view,tr,te,cfg,key,device)
        predictions.extend(dict(model=name,outer_fold=fold['fold'],case_id=rows[i]['case_id'],family_id=rows[i]['family_id'],
            label=int(rows[i]['historical_robust']=='True'),probability=float(v),attempt_id=key) for i,v in zip(te,p))
        new.append(dict(fold=fold['fold'],attempt_id=key,source='continuation_new_refit'))
    if len(predictions)!=426 or len({r['case_id'] for r in predictions})!=426:raise ValueError('Complete matched OOF required')
    save(CACHE/'algorithm-outer-oof.json',predictions)
    save(CACHE/'algorithm-receipt.json',dict(status='complete_all10_outer_folds',cases=426,families=72,
        predictions_sha256=digest(CACHE/'algorithm-outer-oof.json'),selection_freeze_sha256=digest(path),
        exact_fixed_prediction_reuse=reuse,new_refits=new))
    return name

def finalize(device,limit):
    if not all((CACHE/'folds'/str(i)/'adaptive-inner-result.json').exists() for i in range(1,11)):
        raise RuntimeError('Incomplete ten-hypothesis endpoint; preserve partial fits, no uneven OOF claim')
    name=run_algorithm(device,limit)
    save(CACHE/'selection-freeze.json',dict(closed_all_parameter_choices=True,closed_unix=time.time(),
        hypotheses_frozen_before_previous_outer_exposure=True,adaptive_completed_all10=True))
    rows=snapshot()['rows'];model_names=[name,'old_length','rich_counts','rich_counts_mlp'];predictions={}
    predictions[name]=read(CACHE/'algorithm-outer-oof.json')
    for baseline in model_names[1:]:
        folder=DATA_CACHE/'sealed-outer'/baseline
        if read(folder/'receipt.json')['predictions_sha256']!=digest(folder/'private-predictions.json'):raise ValueError('Accepted baseline changed')
        predictions[baseline]=read(folder/'private-predictions.json')
    allpred=[p for name in model_names for p in predictions[name]];save(CACHE/'private-matched-oof.json',allpred)
    models={};family_predictions={}
    for n,pred in predictions.items():
        selected=[next(x for x in rows if x['case_id']==r['case_id']) for r in pred]
        ids,y,p=family_points(selected,[r['probability'] for r in pred]);family_predictions[n]=(ids,y,p)
        folds=[]
        for fi in range(1,11):
            rr=[r for r in pred if r['outer_fold']==fi];ss=[next(x for x in rows if x['case_id']==r['case_id']) for r in rr]
            ii,yy,pp=family_points(ss,[r['probability'] for r in rr]);folds.append(dict(fold=fi,families=len(ii),metrics=metrics(yy,pp)))
        models[n]=dict(pooled_family=metrics(y,p),pooled_row=metrics(np.array([r['label'] for r in pred]),np.array([r['probability'] for r in pred])),
            folds=folds,mean_fold={m:float(np.mean([f['metrics'][m] for f in folds])) for m in folds[0]['metrics']},cases=426,families=72)
    paired=[];ids,y,p=family_predictions[name]
    for baseline in model_names[1:]:
        bi,by,bp=family_predictions[baseline]
        assert ids==bi and np.array_equal(y,by)
        rng=np.random.default_rng(104004);idx0=np.flatnonzero(y==0);idx1=np.flatnonzero(y==1)
        ii0=rng.choice(idx0,(2000,len(idx0)));ii1=rng.choice(idx1,(2000,len(idx1)));ii=np.concatenate((ii0,ii1),1)
        def pointloss(prob):
            z=np.clip(prob,1e-15,1-1e-15);return -(y*np.log(z)+(1-y)*np.log1p(-z))
        def boot_auc(prob):
            gap=prob[ii1][:,:,None]-prob[ii0][:,None,:]
            return ((gap>0)+.5*(gap==0)).mean((1,2))
        delta=np.stack(((pointloss(bp)[ii]-pointloss(p)[ii]).mean(1),boot_auc(p)-boot_auc(bp)),1)
        paired.append(dict(model=name,baseline=baseline,families=72,delta_logloss_improvement=family_logloss(y,bp)-family_logloss(y,p),
            delta_AUROC=metrics(y,p)['AUROC']-metrics(y,bp)['AUROC'],logloss_CI95=np.quantile(delta[:,0],[.025,.975]).tolist(),
            AUROC_CI95=np.quantile(delta[:,1],[.025,.975]).tolist(),uncertainty='Pointwise conditional fixed-family OOF bootstrap; unadjusted, no repeated-fit uncertainty'))
    result=dict(experiment_id='phase-summary-adaptive-v1',status='actual_results_awaiting_independent_POST',cases=426,families=72,
        input_freeze_sha256=digest(FREEZE),code_hashes=code_hashes(),budget=read(CACHE/'budget.json'),models=models,paired_comparisons=paired,
        actual_new_fits=len(list((CACHE/'fits').glob('*/receipt.json'))),exact_reuse=read(CACHE/'algorithm-receipt.json'),
        hypothesis_decisions=[dict(fold=i,base=read(CACHE/'folds'/str(i)/'adaptive-inner-result.json')['round_base_name'],
            decision=read(CACHE/'folds'/str(i)/'adaptive-inner-result.json')['round_decision']) for i in range(1,11)],
        exploratory_posthoc_continuation=True,proposals_frozen_before_previous_outer_exposure=True,
        reference_experiment='phase-summary-study-v1',reference_accepted_commit='d7833e53f622aac82f92d534c51f170ae9331486')
    save(STUDY/'result.json',result)
    save(CACHE/'neutral-post-review-packet.json',dict(result=result,private_oof_path=str(CACHE/'private-matched-oof.json'),
        private_oof_sha256=digest(CACHE/'private-matched-oof.json'),fit_directory=str(CACHE/'fits'),
        algorithm_selection_freeze_sha256=digest(CACHE/'algorithm-selection-freeze.json'),
        readonly_reference_manifest_sha256=digest(CACHE/'readonly-reference.json'),math_proof_sha256=digest(CACHE/'training-math-proof.json')))
    verify_reference(True);return result

def run(device):
    require_gate('run');assert_math_equivalent();b=anchor_budget();limit=Limit(b['absolute_deadline_unix'])
    for i in range(1,11):adaptive(i,device,limit)
    return finalize(device,limit)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('run','supervise'))
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--child-stage')
    a=p.parse_args()
    if a.stage=='supervise':supervised([a.child_stage or 'run','--device',a.device],a.child_stage or 'run')
    else:run(a.device)
if __name__=='__main__':main()
