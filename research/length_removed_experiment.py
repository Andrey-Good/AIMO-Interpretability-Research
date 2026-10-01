"""Four length-shortcut controls on frozen family folds; prepare is label-blind."""
from __future__ import annotations
import argparse
import json
import subprocess
import time
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from research.length_removed_support import CACHE, FREEZE, ROOT, STUDY, Limit, code_hashes, digest, read, require_gate, save, snapshot, supervise, verify_source_arrays
from research.length_removed_features import features, load, prepare, synthetic_checks as feature_checks
from research.length_removed_predictor import family_points, inner_splits, length_decoder, matched_families, metrics, select_and_predict, cached_fit, synthetic_checks as head_checks

GROUPS=('geometry','output','combined','norm_geometry','norm_output')
METHODS=('fixed','bins','summary','matched')

def arm_methods(group):
    return METHODS+('full','normonly') if group in ('geometry','output') else METHODS
PROTOCOL=dict(
    question='Historical robustness prediction under four explicit restrictions on response-length shortcuts',
    unit='Primary: family; arithmetic mean of case probabilities. Row metrics secondary. No token-level statistical independence.',
    data='Frozen426 cases/72 families, unchanged historical labels and10 outer family folds from geometry study v2; old test is exploratory, not pristine.',
    geometry='Generated tokens only; all36blocks x13channels =468. Reuse signed-log source cache; no new raw activations or collection.',
    output='output_metrics[:,0:3]:logZ,entropy,base chosen logp. Policy logp[3] excluded: constant0 under checked greedy source invariant.',
    representations=dict(fixed='256 nearest relative positions spanning first..last token, deterministic rounding; GRU8 and geometry learned linear32.',
        bins='16 relative token bins; each mean and population std concatenated, sequential GRU8, learned linear32 when width>32.',
        summary='Per-coordinate mean,std,q10,q50,q90; sequence-free weighted logistic regression.',
        matched='Same summaries; opposite-label family matching, minimum total absolute mean(log1p generated tokens) gap with prespecified caliper.35. Candidate selection uses matched inner evaluation. Secondary matched population; all outer predictions retained as diagnostics.'),
    evaluation_populations='Primary all-family methods1-3. Method4 is secondary matched-family procedure. All4 additionally evaluated on the SAME outer-fold matched families. All4 best-method/conditional comparisons use the SAME inner-fold prespecified matched families; each candidate still uses its own declared full/matched selection population. Family IDs/pairs/missing IDs stored explicitly.',
    short_sequences='No masks/padding. Fixed positions may repeat. Empty bins repeat nearest token with std0. Such signatures can encode length; actual short counts disclosed.',
    scaling='Train-only equal-family/equal-case weighted moments, scale floor1e-3, zscore clip20; no per-response normalization.',
    search='Within outer train+historical validation only,3 stratified family folds seed1042. GRU lr{.001,.003},epochs{10,30} checkpoints;hidden8,batch16,Adam,BCE caseweights equal family coefficients,gradclip1. Logistic C{.1,1,10}. Mean inner-family logloss selects; refit full outer train excluding outer test. Seed42 refit.',
    combined='Prespecified secondary arms for all4methods, geometry/output coordinate concatenation before same head; never gated or tuned on outer results. Interpret only after separate groups.',
    new_normalization='Per-response/per-coordinate minmax[-1,1], constantspan<=1e-8 becomes0. Geometry first uses existing signed-log; output uses original3metrics. Then train-only zscale. This erases cross-response amplitude/range; existing train-only zscale is not claimed as new normalization.',
    normalization_only='New per-response minmax on original full variable-length sequences, all tokens retained. Fresh full variable-length comparator without per-response minmax uses same head/splits/lr/epochgrid. Full arms lr=.001,epoch checkpoints{1,3}; no padding,onecase/update,compression32 if width>32.',
    conditional_interpretation='Compute all norm+4methods and combined4 ahead of outer results. Per outer fold choose best method by inner family logloss only. Signal criterion: selected inner OOF family AUROC>=.55 and logloss at least.01 below constant.5. Combined condition requires both groups signal in that outer training set. Norm success: full normalized innerlogloss at least.01 below fresh full comparator and innerAUROC>=.55. Norm+selected method interpretation uses that fold base group winner. These inner gates are selection rules, not significance tests.',
    controls='Constant inputs have length-independent shape/content (synthetic invariant). Length-decode probe: Ridgealpha10 on channelmean/std or summary features, family loglength OOF R2/MAE/Spearman vs training-mean intercept. Fresh case-weighted generated-length-only matched-training baseline on identical matched test families; main full-membership CPU length baseline supplied separately.',
    uncertainty='2000 stratified family bootstrap of fixed OOF predictions: conditional intervals only, no training/search uncertainty, no pristine test or confirmatory significance claim. Paired deltas use shared family membership. All24arms plus matched-length baseline disclosed; no posthoc best-arm significance.',
    resources=dict(proposed_hours=8,estimate_hours=[5,7],estimate_measured=False,gpu_reserve_mib=2500,
        maximum_gpu_trajectories=860,maximum_gpu_epochs=21480,maximum_tabular_fits=1100,maximum_ridge_probe_fits=150,
        pilot='Separate hash-gated supervised pilot action:4full-sequence inner fits max3epochs plus combined fixed/bin max30epochs and1combined summary logistic. Pick valid inner train containing the longest sequence, maximize training tokens without labels.<=1200s wall timeout. Fits cached/reused in full series, time charged to original8h anchor. Stops and writes measured forecast; full series requires a separate root resource gate matching pilot SHA. No auto-launch.',
        full_sequence_forecast='4fullarms x10outer x(3inner+1refit)=160fits,<=480epochs. Historical worst full epoch45.746s gives6.10h naive bound; tokens in innertrain smaller. This is an unverified cross-architecture heuristic; reviewed runtime pilot after gate required before committing all work.',
        gpu='RTX3060Ti only, sequential; no other process terminated; no downloads or paid compute'),
    gates='No scientific fits/evaluation until new one-shot Sol preflight review, remarks delivered to user, root gate matching packet/code/input hashes. Fresh different Sol postreview required before accepting results.')

def packet():
    receipt=read(CACHE/'preparation-receipt.json'); frozen=snapshot()
    rows=frozen['rows']; lengths=np.array([int(r['generated_tokens']) for r in rows])
    checks=dict(features=feature_checks(),predictor=head_checks())
    value=dict(status='awaiting_fresh_one_shot_sol_preflight',protocol=PROTOCOL,
        supersedes_packet_sha256='a0afd9aa652a21f0e1bf7f539698bddfb31de9cb17915deea7fb48d18cb2746e',
        code_hashes=code_hashes(),input_freeze_sha256=digest(FREEZE),prepared_sha256=receipt['prepared_sha256'],
        preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json'),
        private_input=str(FREEZE),private_preparation_receipt=str(CACHE/'preparation-receipt.json'),
        cache_shapes=receipt['shapes'],prepared_bytes=receipt['prepared_bytes'],preparation_seconds=receipt['seconds'],
        cases=426,families=72,outer_folds=frozen['folds'],
        length_descriptive=dict(minimum=int(lengths.min()),maximum=int(lengths.max()),
            below256=int((lengths<256).sum()),below16=int((lengths<16).sum())),
        technical_checks=read(CACHE/'technical-checks-v2.json'),technical_checks_sha256=digest(CACHE/'technical-checks-v2.json'),
        matching_membership=matching_membership(rows,frozen['folds']),
        checks=checks,executed=dict(scientific_fits=0,scientific_evaluations=0))
    save(CACHE/'neutral-pre-review-packet.json',value)
    save(STUDY/'checkpoint.json',{k:v for k,v in value.items() if k not in ('outer_folds','private_input','private_preparation_receipt','matching_membership')})
    return value

def matching_membership(rows,folds):
    out=[]
    for outer in folds:
        tr=[r for r in rows if r['family_id'] in set(outer['train']+outer['validation'])]
        te=[r for r in rows if r['family_id'] in set(outer['test'])]
        ids,pairs=matched_families(te);inner=[]
        for ii,(a,b) in enumerate(inner_splits(tr),1):
            val=[tr[i] for i in b];vids,vpairs=matched_families(val)
            if not vpairs: raise ValueError('No matched inner evaluation pair')
            inner.append(dict(inner_fold=ii,families=vids,pairs=vpairs,
                missing_families=sorted({r['family_id'] for r in val}-set(vids))))
        out.append(dict(outer_fold=outer['fold'],outer_matched_families=ids,outer_pairs=pairs,
            outer_missing_families=sorted({r['family_id'] for r in te}-set(ids)),inner_common_matched_population=inner))
    return out

def pilot_spec(frozen):
    rows=frozen['rows'];longest=max(rows,key=lambda r:int(r['generated_tokens']))['case_id'];choices=[]
    for outer in frozen['folds']:
        train_indices=[i for i,r in enumerate(rows) if r['family_id'] in set(outer['train']+outer['validation'])]
        train=[rows[i] for i in train_indices]
        for inner,(a,b) in enumerate(inner_splits(train),1):
            aa=[train_indices[i] for i in a];bb=[train_indices[i] for i in b]
            if longest in {rows[i]['case_id'] for i in aa}:
                choices.append((sum(int(rows[i]['generated_tokens']) for i in aa),outer['fold'],inner,aa,bb))
    _,fold,inner,a,b=max(choices,key=lambda v:(v[0],-v[1],-v[2]))
    return dict(outer_fold=fold,inner_fold=inner,train_indices=a,validation_indices=b,longest_case_id=longest,
        longest_tokens=max(int(rows[i]['generated_tokens']) for i in a))

def pilot(device,hours):
    import os
    if os.environ.get('AIMO_LENGTH_SUPERVISED')!='pilot': raise RuntimeError('Use supervise-pilot; no unbounded pilot')
    require_gate('pilot');started=time.time();limit=Limit(hours,float(os.environ['AIMO_LENGTH_DEADLINE']))
    verify_source_arrays();frozen=snapshot();rows=frozen['rows'];arrays=load();spec=pilot_spec(frozen)
    environment=check_gpu() if device=='cuda' else {'device':'cpu'};attempts=[]
    arms=[(g,m) for g in ('geometry','output') for m in ('full','normonly')]+[('combined','fixed'),('combined','bins'),('combined','summary')]
    for group,method in arms:
        limit.check();x=features(arrays,group,method);sequential=x.ndim==3
        checkpoints=(1,3) if method in ('full','normonly') else (10,30)
        pred,state=cached_fit(x[spec['train_indices']],[rows[i] for i in spec['train_indices']],
            x[spec['validation_indices']],[rows[i] for i in spec['validation_indices']],
            {'lr':.001} if sequential else {'C':.1},device if sequential else 'cpu',limit,
            seed=42+spec['inner_fold'],checkpoints=checkpoints if sequential else None,
            context=dict(group=group,method=method,outer_fold=spec['outer_fold'],inner_fold=spec['inner_fold'],phase='inner'))
        attempts.append(state['attempt_id'])
    receipt=dict(status='completed_awaiting_root_resource_gate',packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),
        spec=spec,attempt_ids=attempts,seconds=time.time()-started,environment=environment,
        scientific_gpu_fits=6,scientific_logistic_fits=1,max_gpu_epochs=72,outer_predictions=0,
        full_series_launched=False)
    receipt['forecast']=forecast_remaining(frozen,attempts)
    save(CACHE/'pilot-receipt.json',receipt)
    save(STUDY/'pilot-checkpoint.json',{k:v for k,v in receipt.items() if k not in ('spec','attempt_ids')})
    return receipt

def forecast_remaining(frozen,pilot_ids):
    observed=[read(CACHE/'fit-attempts'/(key+'.json')) for key in pilot_ids]
    def rate(group,method):
        choices=[r for r in observed if r['identity']['context']['method']==method and (method not in ('full','normonly') or r['identity']['context']['group']==group)]
        if not choices: raise ValueError('No measured rate for forecast')
        rates=[]
        for r in choices:
            ep=max(r['identity']['checkpoints'] or [1]);checks=len(r['identity']['checkpoints'] or [1])
            if method in ('full','normonly'):work=r['train_tokens']*ep+r['evaluation_tokens']*checks
            else:
                size=256 if method=='fixed' else 16
                work=(len(r['identity']['train_case_ids'])*ep+len(r['identity']['evaluation_case_ids'])*checks)*size
            rates.append(r['seconds']/work)
        return max(rates)
    tasks=[];rows=frozen['rows']
    for group in GROUPS:
        for method in arm_methods(group):
            if method not in ('fixed','bins','full','normonly'): continue
            full=method in ('full','normonly');eps=3 if full else 30
            for outer in frozen['folds']:
                tr=[r for r in rows if r['family_id'] in set(outer['train']+outer['validation'])]
                te=[r for r in rows if r['family_id'] in set(outer['test'])]
                parts=[([tr[i] for i in a],[tr[i] for i in b],ii) for ii,(a,b) in enumerate(inner_splits(tr),1)]+[(tr,te,0)]
                for train,evaluation,inner in parts:
                    for lr in ((.001,) if full or inner==0 else (.001,.003)):
                        context=dict(group=group,method=method,outer_fold=outer['fold'],inner_fold=inner,phase='inner' if inner else 'outer_refit')
                        already=any(r['identity']['context']==context and r['identity']['candidate'].get('lr')==lr for r in observed)
                        if full:work=sum(int(r['generated_tokens']) for r in train)*eps+sum(int(r['generated_tokens']) for r in evaluation)*(2 if inner else 1)
                        else:work=(len(train)*eps+len(evaluation)*(2 if inner else 1))*(256 if method=='fixed' else 16)
                        tasks.append(dict(context=context,lr=lr,work_units=work,seconds=0 if already else work*rate(group,method),pilot_reused=already))
    cpu_fit=max(r['seconds'] for r in observed if r['identity']['context']['method']=='summary')
    gpu_seconds=sum(t['seconds'] for t in tasks)
    cpu_seconds=(1099*cpu_fit+150*cpu_fit)+1500
    total=(gpu_seconds+cpu_seconds+len(tasks)*2)*1.3
    remaining=max(0,read(CACHE/'budget-anchor.json')['deadline_unix']-time.time())
    return dict(gpu_tasks=tasks,remaining_gpu_forecast_seconds=gpu_seconds,cpu_forecast_seconds=cpu_seconds,
        setup_seconds=len(tasks)*2,safety_multiplier=1.3,remaining_forecast_seconds=total,
        actual_remaining_budget_seconds=remaining,required_margin_seconds=600,
        fits_within_remaining_budget=total+600<=remaining,
        rate_model='Pilot train+checkpointprediction workload, max measured rate per fullgroup/normalization or fixed/bin representation. Worst winner epochs,larger outer refit;CPU largest summary single measured fit used as proxy plus1500s aggregation. Heuristic,not bound.',
        pilot_scientific_fits_reused=True,total_series_gpu_fit_maximum=860,total_series_logistic_fit_maximum=1100,total_series_ridge_fit_maximum=150)

def bootstrap(y,p,seed=1042):
    rng=np.random.default_rng(seed); negatives=np.flatnonzero(y==0); positives=np.flatnonzero(y==1)
    values={k:[] for k in metrics(y,p)}
    for _ in range(2000):
        idx=np.r_[rng.choice(negatives,len(negatives),replace=True),rng.choice(positives,len(positives),replace=True)]
        for k,v in metrics(y[idx],p[idx]).items(): values[k].append(v)
    return {k:np.quantile(v,[.025,.975]).tolist() for k,v in values.items()}

def check_gpu():
    import torch
    text=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free','--format=csv,noheader,nounits'],text=True).strip()
    name,free=text.rsplit(',',1)
    if '3060 Ti' not in name or int(free)<3000:
        raise RuntimeError('Insufficient space for2500MiB GPU reserve before run')
    total=torch.cuda.get_device_properties(0).total_memory
    free_bytes=int(free)*1024**2
    torch.cuda.set_per_process_memory_fraction(min(.15,max(0,(free_bytes-2500*1024**2)/total)),0)
    return dict(observed=text,process_fraction_cap=.15,reserve_mib=2500)

def run(device,hours):
    import os
    if os.environ.get('AIMO_LENGTH_SUPERVISED')!='run': raise RuntimeError('Use supervise action for externally enforced owned-process deadline')
    packet_value=require_gate('run')
    if hours>packet_value['protocol']['resources']['proposed_hours']: raise ValueError('Budget expansion requires new gate')
    limit=Limit(hours,float(os.environ['AIMO_LENGTH_DEADLINE'])); started=time.monotonic();verify_source_arrays();frozen=snapshot(); rows=frozen['rows']; arrays=load()
    environment=check_gpu() if device=='cuda' else {'device':'cpu'}
    oof=[]; decoders=[]; receipts=[]
    length_x=np.log1p(np.array([int(r['generated_tokens']) for r in rows]))[:,None]
    for outer in frozen['folds']:
        trainf=set(outer['train']+outer['validation']);testf=set(outer['test'])
        train=[i for i,r in enumerate(rows) if r['family_id'] in trainf];test=[i for i,r in enumerate(rows) if r['family_id'] in testf]
        p,receipt=select_and_predict(length_x,rows,train,test,'matched','cpu',limit,group='matched_length',outer_fold=outer['fold'])
        matched,pairs=matched_families([rows[i] for i in test]);receipt.update(group='matched_length',method='matched',outer_fold=outer['fold'],test_pairing=pairs);receipts.append(receipt)
        for i,prob in zip(test,p):
            r=rows[i];oof.append(dict(group='matched_length',method='matched',fold=outer['fold'],case_id=r['case_id'],family_id=r['family_id'],label=int(r['historical_robust']=='True'),probability=float(prob),matched_evaluation=r['family_id'] in matched))
    # Groups run in requested order, then prespecified combination. Sequential GPU use.
    for group in GROUPS:
        for method in arm_methods(group):
            x=features(arrays,group,method)
            for outer in frozen['folds']:
                limit.check(); trainf=set(outer['train']+outer['validation']); testf=set(outer['test'])
                train=[i for i,r in enumerate(rows) if r['family_id'] in trainf]; test=[i for i,r in enumerate(rows) if r['family_id'] in testf]
                p,receipt=select_and_predict(x,rows,train,test,method,device,limit,group=group,outer_fold=outer['fold'])
                matched,pairs=matched_families([rows[i] for i in test])
                receipt.update(group=group,method=method,outer_fold=outer['fold'],test_pairing=pairs)
                receipts.append(receipt)
                for i,prob in zip(test,p):
                    r=rows[i]; oof.append(dict(group=group,method=method,fold=outer['fold'],case_id=r['case_id'],family_id=r['family_id'],label=int(r['historical_robust']=='True'),probability=float(prob),matched_evaluation=r['family_id'] in matched))
                if method in METHODS[:3]:
                    ids,target,pred,constant=length_decoder(x,rows,train,test,limit)
                    decoders.extend(dict(group=group,method=method,fold=outer['fold'],family_id=f,target_loglength=float(t),prediction=float(p),training_mean=float(c)) for f,t,p,c in zip(ids,target,pred,constant))
                save(CACHE/'fit-receipts.json',receipts)
                write_jsonl(CACHE/'oof.jsonl',oof); write_jsonl(CACHE/'length-decodability.jsonl',decoders)
                print(json.dumps(dict(group=group,method=method,fold=outer['fold'],completed_fits=len(receipts),seconds=round(time.monotonic()-started))),flush=True)
    result=summarize(rows,oof,decoders)
    decisions=conditional_decisions(receipts);save(CACHE/'train-only-decisions.json',decisions)
    result['selected_procedure_metrics']=selected_procedures(oof,decisions)
    result['train_only_conditional_decisions']=[dict(r,groups={g:{k:v for k,v in q.items() if k!='selection_case_ids'} for g,q in r['groups'].items()}) for r in decisions]
    result['private_train_only_decisions_sha256']=digest(CACHE/'train-only-decisions.json')
    result.update(status='completed_awaiting_new_independent_postreview',complete=True,wall_seconds=time.monotonic()-started,
        code_hashes=code_hashes(),input_freeze_sha256=digest(FREEZE),packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),
        environment=environment,private_oof_sha256=digest(CACHE/'oof.jsonl'),protocol=PROTOCOL)
    save(STUDY/'result.json',result); save(CACHE/'neutral-post-review-packet.json',result)
    return result

def write_jsonl(path,records):
    tmp=path.with_suffix('.tmp'); tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records),encoding='utf-8');tmp.replace(path)

def summarize(rows,oof,decoders):
    summaries=[]
    for group in GROUPS+('matched_length',):
        for method in (('matched',) if group=='matched_length' else arm_methods(group)):
            selected=[r for r in oof if r['group']==group and r['method']==method]
            if len(selected)!=426: raise ValueError('Incomplete OOF coverage')
            subsets=('all426','matched_by_outer_fold') if method in METHODS else ('all426',)
            for subset in subsets:
                use=[r for r in selected if subset=='all426' or r['matched_evaluation']]
                rs=[dict(case_id=r['case_id'],family_id=r['family_id'],historical_robust=str(bool(r['label']))) for r in use]
                ids,y,p=family_points(rs,[r['probability'] for r in use])
                summaries.append(dict(group=group,method=method,subset=subset,cases=len(use),families=len(ids),
                    primary=method in METHODS[:3] and subset=='all426',population='secondary_matched' if subset=='matched_by_outer_fold' else 'all_families',
                    family=metrics(y,p),family_conditional_95_CI=bootstrap(y,p),row=metrics(np.array([r['label'] for r in use]),np.array([r['probability'] for r in use]))))
    decoding=[]
    for group in GROUPS:
        for method in METHODS[:3]:
            values=[r for r in decoders if r['group']==group and r['method']==method]
            y=np.array([r['target_loglength'] for r in values]); p=np.array([r['prediction'] for r in values]); c=np.array([r['training_mean'] for r in values])
            decoding.append(dict(group=group,method=method,families=len(values),R2=float(r2_score(y,p)),MAE=float(mean_absolute_error(y,p)),
                Spearman=float(spearmanr(y,p).statistic),constant_R2=float(r2_score(y,c)),constant_MAE=float(mean_absolute_error(y,c))))
    comparisons=[]
    def paired(group,method,reference_group,reference_method,matched=False):
        a=[r for r in oof if r['group']==group and r['method']==method and (not matched or r['matched_evaluation'])]
        b={r['case_id']:r for r in oof if r['group']==reference_group and r['method']==reference_method}
        rs=[dict(family_id=r['family_id'],historical_robust=str(bool(r['label']))) for r in a]
        ids,y,p=family_points(rs,[r['probability'] for r in a]); bid,by,q=family_points(rs,[b[r['case_id']]['probability'] for r in a])
        if ids!=bid or not np.array_equal(y,by): raise ValueError('Paired comparison membership mismatch')
        rng=np.random.default_rng(1042); strata=[np.flatnonzero(y==v) for v in (0,1)]; values=[]
        def deltas(ii):
            m=metrics(y[ii],p[ii]);ref=metrics(y[ii],q[ii])
            return [m['AUROC']-ref['AUROC'],ref['logloss']-m['logloss'],ref['Brier']-m['Brier']]
        for _ in range(2000):
            ii=np.r_[*[rng.choice(s,len(s),replace=True) for s in strata]];values.append(deltas(ii))
        ci=np.quantile(values,[.025,.975],axis=0)
        comparisons.append(dict(group=group,method=method,reference_group=reference_group,reference_method=reference_method,
            subset='matched_by_outer_fold' if matched else 'all426',families=len(ids),
            benefit_positive=dict(zip(('AUROC_delta','logloss_reduction','Brier_reduction'),deltas(np.arange(len(y))))),
            conditional95CI={k:ci[:,i].tolist() for i,k in enumerate(('AUROC_delta','logloss_reduction','Brier_reduction'))}))
    for group in ('geometry','output'):
        paired(group,'normonly',group,'full')
        for method in METHODS:
            paired('norm_'+group,method,group,method,matched=method=='matched')
    for group in GROUPS:
        paired(group,'matched','matched_length','matched',matched=True)
        for method in METHODS[:3]: paired(group,'matched',group,method,matched=True)
    for method in METHODS:
        for group in ('geometry','output'):
            paired('combined',method,group,method,matched=method=='matched')
    return dict(cases=426,families=72,strategies=24,summary=summaries,length_decoding=decoding,paired_comparisons=comparisons,
        limitations=['Exploratory reused outer test','Conditional bootstrap ignores fit/search uncertainty','No multiplicity-adjusted significance claim',
            'Fixed representations may still encode length through content','Matching uses only mean log generated length, does not guarantee total length removal',
            'Matched subset changes target population; compare only same families','No seed stability estimate','Full sequence geometry/output source cache not duplicated'])

def conditional_decisions(receipts):
    def inner_score(receipt,matched=False):
        winning=[r for r in receipt['inner_records'] if r['candidate']==receipt['winner']]
        rr=[]; pp=[]
        for item in winning:
            for case_id,p in zip(item['validation_case_ids'],item['probabilities']):
                if matched and case_id not in item['matched_validation_case_ids']: continue
                row=next(r for r in snapshot()['rows'] if r['case_id']==case_id)
                rr.append(row);pp.append(p)
        _,y,p=family_points(rr,pp)
        return metrics(y,p)
    out=[]
    for fold in range(1,11):
        groups={}
        for group in ('geometry','output'):
            base=[r for r in receipts if r['group']==group and r['outer_fold']==fold and r['method'] in METHODS]
            memberships=[sorted(cid for item in r['inner_records'] if item['candidate']==r['winner'] for cid in item['matched_validation_case_ids']) for r in base]
            if any(ids!=memberships[0] for ids in memberships[1:]): raise ValueError('Method selection populations differ')
            winner=min(base,key=lambda r:inner_score(r,True)['logloss']); score=inner_score(winner,True)
            full=next(r for r in receipts if r['group']==group and r['outer_fold']==fold and r['method']=='full')
            norm=next(r for r in receipts if r['group']==group and r['outer_fold']==fold and r['method']=='normonly')
            fullscore=inner_score(full);normscore=inner_score(norm)
            groups[group]=dict(selected_method=winner['method'],inner_score=score,
                selection_population='common_inner_matched_families',selection_case_ids=memberships[0],
                signal_gate=score['AUROC']>=.55 and score['logloss']<np.log(2)-.01,
                normalization_success=normscore['AUROC']>=.55 and normscore['logloss']<fullscore['logloss']-.01,
                full_comparator_inner_score=fullscore,normalization_only_inner_score=normscore)
        combo=min(METHODS,key=lambda method:sum(inner_score(next(r for r in receipts if r['group']==g and r['outer_fold']==fold and r['method']==method),True)['logloss'] for g in ('geometry','output')))
        out.append(dict(outer_fold=fold,groups=groups,combined_gate=all(v['signal_gate'] for v in groups.values()),
                        combined_method_selected_on_train_only=combo))
    return out

def selected_procedures(oof,decisions):
    """Outer predictions of train-selected procedures, never best pooled outer arm."""
    chosen=[];byfold={r['outer_fold']:r for r in decisions}
    lookup={(r['group'],r['method'],r['case_id']):r for r in oof}
    reference=[r for r in oof if r['group']=='geometry' and r['method']=='fixed' and r['matched_evaluation']]
    for r in reference:
        decision=byfold[r['fold']]
        for group in ('geometry','output'):
            rule=decision['groups'][group];method=rule['selected_method']
            base=lookup[(group,method,r['case_id'])]
            chosen.append(dict(base,procedure=group+'_selected_on_common_matched_inner',selection_population='common_inner_matched',evaluation_population='common_outer_matched'))
            normgroup='norm_'+group if rule['normalization_success'] else group
            pred=lookup[(normgroup,method,r['case_id'])]
            chosen.append(dict(pred,procedure=group+'_conditional_norm_plus_selected',normalization_gate=rule['normalization_success'],evaluation_population='common_outer_matched'))
        method=decision['combined_method_selected_on_train_only'];base=lookup[('combined',method,r['case_id'])]
        chosen.append(dict(base,procedure='conditional_combined_selected',probability=base['probability'] if decision['combined_gate'] else .5,
                           combined_gate=decision['combined_gate'],fallback='constant.5',evaluation_population='common_outer_matched'))
    write_jsonl(CACHE/'selected-procedure-oof.jsonl',chosen);result=[]
    for name in sorted({r['procedure'] for r in chosen}):
        values=[r for r in chosen if r['procedure']==name]
        rows=[dict(family_id=r['family_id'],historical_robust=str(bool(r['label']))) for r in values]
        ids,y,p=family_points(rows,[r['probability'] for r in values])
        result.append(dict(procedure=name,cases=len(values),families=len(ids),evaluation_population='common_outer_matched',
            family=metrics(y,p),conditional95CI=bootstrap(y,p)))
    return dict(metrics=result,private_prediction_sha256=digest(CACHE/'selected-procedure-oof.jsonl'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','packet','run','pilot','supervise','supervise-pilot']);parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');parser.add_argument('--hours',type=float,default=8)
    args=parser.parse_args()
    if args.action=='prepare': result=prepare()
    elif args.action=='packet': result=packet()
    elif args.action=='supervise': result=supervise(args.device,args.hours,phase='run')
    elif args.action=='supervise-pilot': result=supervise(args.device,args.hours,phase='pilot')
    elif args.action=='pilot': result=pilot(args.device,args.hours)
    else: result=run(args.device,args.hours)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cache_arrays','outer_folds','protocol')},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
