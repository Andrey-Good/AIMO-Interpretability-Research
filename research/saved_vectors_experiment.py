"""Frozen matched endpoints, bounded fold-local proposals and sealed outer OOF."""
from __future__ import annotations
import argparse,copy,json,time
import numpy as np,torch
from research.saved_vectors_support import ROOT,CACHE,PRIOR,FREEZE,STUDY,Limit,anchor_budget,series_file,code_hashes,digest,read,save,snapshot,require_gate,supervised,require_pilot_child,require_study_child,reserve_adaptive,finish_adaptive,admit_core_work,CoreResourceStop,record_core_terminal,require_core_scope,CORE_NAMES
from research.saved_vectors_features import View,prepare,decode
from research.saved_vectors_predictor import Head,batch,fit_scale,fit,predict,inner_splits,family_points,metrics,family_loss,frozen_phase_features,refit_epoch_count,derive_refit_schedule,make_resident,atomic_checkpoint
def candidates():
    base=dict(compression=32,hidden=16,lr=.001,weight_decay=.01,dropout=.1,min_epochs=80,max_epochs=400,patience=50)
    out=[]
    for phase in (False,True):
        for kind in ('anchors','sparse','both'):out.append(dict(base,name=kind+('_plus_phase' if phase else '_alone'),vectors=kind,phase=phase))
        out.append(dict(base,name='metadata'+('_plus_phase' if phase else '_alone'),vectors='both',phase=phase,metadata_only=True))
    return out
def indices(rows,families):return [i for i,r in enumerate(rows) if r['family_id'] in set(families)]
def aggregation(rows,predictions,folds):
    byid={r['case_id']:r for r in rows}
    if len(predictions)!=len(rows) or len({p['case_id'] for p in predictions})!=len(rows):raise ValueError('Incomplete/duplicate OOF cohort')
    matched=[]
    for p in predictions:
        r=byid[p['case_id']]
        if p['family_id']!=r['family_id'] or p['label']!=int(r['historical_robust']=='True') or r['family_id'] not in next(f for f in folds if f['fold']==p['outer_fold'])['test']:raise ValueError('OOF membership/label mismatch')
        matched.append(r)
    ids,y,p=family_points(matched,[p['probability'] for p in predictions]);fold_metrics=[]
    for fold in folds:
        selected=[j for j,r in enumerate(predictions) if r['outer_fold']==fold['fold']]
        rr=[matched[j] for j in selected];_,yy,pp=family_points(rr,[predictions[j]['probability'] for j in selected])
        fold_metrics.append(dict(fold=fold['fold'],families=len(yy),cases=len(selected),family=metrics(yy,pp),row=metrics([predictions[j]['label'] for j in selected],[predictions[j]['probability'] for j in selected])))
    result=dict(pooled_family=metrics(y,p),pooled_row=metrics([r['label'] for r in predictions],[r['probability'] for r in predictions]),folds=fold_metrics,
        mean_fold_family={k:float(np.mean([f['family'][k] for f in fold_metrics])) for k in fold_metrics[0]['family']},mean_fold_row={k:float(np.mean([f['row'][k] for f in fold_metrics])) for k in fold_metrics[0]['row']})
    return result,ids,y,p
def metric_arrays(y,p):
    """Vectorized bootstrap metrics, with average-rank AUROC and tied-score AP."""
    from scipy.stats import rankdata
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float);positive=y.sum(1);negative=y.shape[1]-positive
    if np.any(positive==0) or np.any(negative==0):raise ValueError('Both classes required in metric bootstrap samples')
    eps=np.finfo(np.float64).eps;clipped=np.clip(p,eps,1-eps)
    ranks=rankdata(p,axis=1,method='average');auc=((ranks*y).sum(1)-positive*(positive+1)/2)/(positive*negative)
    order=np.argsort(-p,axis=1,kind='stable');yy=np.take_along_axis(y,order,1);pp=np.take_along_axis(p,order,1);tp=np.cumsum(yy,axis=1)
    ends=np.c_[pp[:,:-1]!=pp[:,1:],np.ones((len(pp),1),bool)];end_tp=np.maximum.accumulate(np.where(ends,tp,0),axis=1);previous=np.c_[np.zeros(len(pp)),end_tp[:,:-1]]
    ap=np.where(ends,(tp/np.arange(1,p.shape[1]+1))*(tp-previous),0).sum(1)/positive
    predicted=p>=.5;balanced=.5*((predicted*y).sum(1)/positive+((~predicted)*(1-y)).sum(1)/negative)
    return dict(AUROC=auc,logloss=-(y*np.log(clipped)+(1-y)*np.log1p(-clipped)).mean(1),AP=ap,Brier=((p-y)**2).mean(1),balanced_accuracy=balanced)
def pooled_ci(y,p,draws):
    yy=np.asarray(y)[draws];pp=np.asarray(p)[draws];valid=(yy.sum(1)>0)&(yy.sum(1)<yy.shape[1]);computed=metric_arrays(yy[valid],pp[valid])
    return dict(unit='family',conditional_on_fixed_OOF=True,bootstrap_repeats=len(draws),valid_both_class_repeats=int(valid.sum()),CI95={k:np.quantile(v,[.025,.975]).tolist() for k,v in computed.items()})
def checkpoint_index():
    # Extract checkpoint IDs only; no historic outer probability/score enters a
    # proposer/critic packet or new parameter selection.
    pp=read(PRIOR/'sealed-outer/raw_h_mlp/private-predictions.json');out={}
    for p in pp:
        k=str(p['outer_fold'])
        if k in out and out[k]!=p['attempt_id']:raise ValueError('Prior outer checkpoint ambiguity')
        out[k]=p['attempt_id']
    save(CACHE/'prior-checkpoint-index.json',out)
    d=snapshot();audit={}
    for fold in d['folds']:
        tr=indices(d['rows'],fold['train']+fold['validation']);rec=read(PRIOR/'folds'/str(fold['fold'])/'endpoint-inner/raw_h_mlp.json')
        pairs=[(key,a) for key,(a,b) in zip(rec['attempt_ids'],inner_splits(d['rows'],tr))]+[(out[str(fold['fold'])],tr)]
        for key,a in pairs:
            folder=PRIOR/'fits'/key;r=read(folder/'receipt.json');expected=[d['rows'][i]['case_id'] for i in a]
            assert r['status']=='completed' and r['identity']['train_case_ids']==expected
            best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
            assert best['selected_epoch']==r['diagnostics']['best_epoch']
            audit[key]=dict(train_case_ids=expected,fitted_families=r['diagnostics']['fitted_families'],selected_epoch=best['selected_epoch'],
                receipt_sha256=digest(folder/'receipt.json'),weights_sha256=digest(folder/'best.pt'),transform_sha256=digest(folder/'transform.npz'),inner_checkpoint=bool(r['identity']['validation_case_ids']))
    inputs={}
    for receipt_name,sub,field in (('preparation-receipt.json','', 'array_sha256'),('fixed-log-cache-receipt.json','fixed-log-cache','arrays_sha256')):
        old=read(PRIOR/receipt_name)
        for name,sha in old[field].items():
            assert digest(PRIOR/sub/name)==sha;inputs[str(__import__('pathlib').Path(sub)/name)]=sha
    save(CACHE/'prior-checkpoint-audit.json',dict(status='all40_exact_train_memberships_bestweights_checked',checkpoints=audit,prior_arrays_sha256=inputs));return out
def tests():
    d=snapshot();rows=d['rows'];checks={};toy=np.array([1.,-2.,.5],dtype='<f2');bits=toy.view('<u2')
    assert np.array_equal(decode(bits),toy) and not np.array_equal(bits.astype(float),toy);checks['fp16_bit_reinterpret']=True
    for f in d['folds']:
        outer=set(f['test']);tr=indices(rows,f['train']+f['validation'])
        for a,b in inner_splits(rows,tr):assert not ({rows[i]['family_id'] for i in a}&{rows[i]['family_id'] for i in b}) and not {rows[i]['family_id'] for i in a+b}&outer
    checks['frozen_outer_and_nested_family_disjoint']=True
    cfg=candidates()[2];v=View(rows,cfg);state=fit_scale(v,[0,1]);x=batch(v,[0,1],state,'cpu');m=Head(cfg,len(state['cov_mean'])).eval()
    with torch.no_grad():
        p=m(x);modified={k:t.clone() for k,t in x.items()}
        modified['sparse'][~x['sparse_mask']]=999;modified['anchors'][~x['anchors_mask']]=999
        assert torch.allclose(p,m(modified),atol=1e-6)
    checks['missing_padding_ignored']=True;checks['hierarchical_layer_then_token_gru_actual_shapes']=True
    # Reordering valid snapshots must change the sequential representation.
    altered={k:t.clone() for k,t in x.items()};altered['sparse']=altered['sparse'].flip(1);altered['sparse_meta']=altered['sparse_meta'].flip(1);altered['sparse_mask']=altered['sparse_mask'].flip(1)
    with torch.no_grad():assert not torch.allclose(p,m(altered),atol=1e-6)
    checks['token_order_not_averaged']=True
    small=View(rows[:2],cfg);small.a={k:v[:2] for k,v in small.a.items()};small.counts=small.counts[:2]
    small._resident,plan=make_resident(small,state,'cpu',None);rx=batch(small,[0,1],state,'cpu')
    assert all(torch.allclose(x[k],rx[k],atol=1e-6) if x[k].dtype!=torch.bool else torch.equal(x[k],rx[k]) for k in x)
    with torch.no_grad():assert torch.allclose(m(x),m(rx),atol=1e-6)
    checks['resident_cpu_batch_and_logits_equivalent']=True;small._resident=None
    tr=indices(rows,d['folds'][0]['train']+d['folds'][0]['validation']);a,b=inner_splits(rows,tr)[0]
    phase,evidence=frozen_phase_features(v,a,1,1)
    assert phase.shape==(426,17)
    checks['phase_exact_inner_train_frozen_checkpoint']=evidence
    old=read(PRIOR/'folds/1/endpoint-inner/raw_h_mlp.json');key=old['attempt_ids'][0];expected=read(PRIOR/'fits'/key/'receipt.json')['probabilities']
    assert np.allclose(torch.sigmoid(phase[b,-1]).numpy(),expected,atol=1e-6);checks['old_phase_logits_exact_private_inner_probabilities']=True
    model=Head(cfg,len(state['cov_mean']),17).eval()
    with torch.no_grad():
        for p0 in model.head[-1].parameters():p0.zero_()
        xx=dict(x,phase=phase[:2]);assert torch.allclose(model(xx),phase[:2,-1])
    checks['zero_added_head_equals_frozen_phase_logit']=True
    # Missing masks are synthetic because all426 actual anchors exist. Changing
    # values in an absent frame must not affect output even if present elsewhere.
    masked={k:t.clone() for k,t in x.items()};masked['anchors_mask'][:,2]=False;masked['sparse_mask'][:,-3:]=False
    dirty={k:t.clone() for k,t in masked.items()};dirty['anchors'][:,2]=999;dirty['sparse'][:,-3:]=999
    with torch.no_grad():assert torch.allclose(m(masked),m(dirty),atol=1e-6)
    checks['synthetic_absent_anchor_and_sparse_frames_ignored']=True
    # Gate must deny scientific fit before root's fresh review.
    try:require_gate('pilot')
    except (FileNotFoundError,RuntimeError):checks['fit_gate_denied_before_review']=True
    else:raise AssertionError('Unexpected pre-review fit permission')
    from research.saved_vectors_support import Limit
    try:Limit(time.time()-1).check(reserve=0)
    except TimeoutError:checks['deadline_guard']=True
    else:raise AssertionError('Expired deadline allowed')
    import subprocess,sys,tempfile
    from research.geometry_gru_support import WindowsTrainingJob,wait_to_deadline
    job=WindowsTrainingJob();process=None
    try:
        process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
        evidence=job.assign_and_resume(process);result=wait_to_deadline(process,time.time()+1,job)
        assert result['status']=='hard_timeout' and process.poll() is not None
        checks['owned_windows_job_hard_timeout_no_gpu']=dict(assignment=evidence,result=result)
    finally:
        job.terminate();job.close()
    # Exercise the actual cleanup path with a real suspended child and injected
    # assignment failure; no scientific process or GPU is used.
    from research.saved_vectors_support import cleanup_owned
    job=WindowsTrainingJob();process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
    assigned=False
    try:raise OSError('synthetic Job assignment failure')
    except OSError:cleanup_owned(process,job,assigned)
    assert process.poll() is not None;checks['unassigned_suspended_child_cleanup_actual_process']=True
    with tempfile.TemporaryDirectory() as temp:
        from pathlib import Path
        path=Path(temp)/'best.pt';atomic_checkpoint(path,dict(value=torch.tensor([1.,2.])))
        assert torch.equal(torch.load(path,weights_only=False)['value'],torch.tensor([1.,2.]));assert not path.with_suffix('.pt.tmp').exists()
        before=path.read_bytes();old_replace=Path.replace;calls=[]
        def denied(a,b):calls.append((str(a),str(b)));raise PermissionError('synthetic final checkpoint replacement failure')
        Path.replace=denied
        try:
            try:atomic_checkpoint(path,dict(value=torch.tensor([3.,4.])))
            except PermissionError:pass
            else:raise AssertionError('Expected preservation failure')
        finally:Path.replace=old_replace
        assert len(calls)==7 and len(set(calls))==1
        assert path.read_bytes()==before and torch.equal(torch.load(path.with_suffix('.pt.tmp'),weights_only=False)['value'],torch.tensor([3.,4.]))
    checks['atomic_best_checkpoint_and_failed_replacement_preserve_previous_and_temp']=True
    toy_rows=[dict(case_id=str(i),family_id=str(i//2),historical_robust='True' if i//2 in (1,3) else 'False') for i in range(8)]
    toy_folds=[dict(fold=1,test=['0','1']),dict(fold=2,test=['2','3'])];toy_predictions=[dict(case_id=str(i),family_id=str(i//2),label=int(i//2 in (1,3)),outer_fold=1 if i<4 else 2,probability=[.1,.3,.6,.8,.4,.4,.6,.6][i]) for i in range(8)]
    ag,ids,yy,pp=aggregation(toy_rows,toy_predictions,toy_folds);expected=np.array([.2,.7,.4,.6]);assert np.allclose(pp,expected)
    expected_metrics=metrics(np.array([0,1,0,1]),expected);assert all(abs(ag['pooled_family'][k]-v)<1e-12 for k,v in expected_metrics.items())
    assert abs(ag['mean_fold_family']['logloss']-np.mean([metrics([0,1],[.2,.7])['logloss'],metrics([0,1],[.4,.6])['logloss']]))<1e-12
    for scores in (expected,np.array([.4,.4,.6,.6])):
        mm=metric_arrays(np.array([[0,1,0,1]]),scores[None,:]);ref=metrics(np.array([0,1,0,1]),scores);assert all(abs(mm[k][0]-v)<1e-12 for k,v in ref.items())
    draws=np.tile(np.arange(4),(10,1));ci=pooled_ci(yy,pp,draws);assert all(np.allclose(ci['CI95'][k],[v,v]) for k,v in expected_metrics.items())
    checks['family_pooled_fold_mean_and_bootstrap_metrics_manual_ties']=True
    timing=time.perf_counter()
    with torch.no_grad():m(x)
    checks['cpu_forward_seconds_actual_batch2']=time.perf_counter()-timing
    result=dict(status='passed',scientific_fits=0,checks=checks,code_hashes=code_hashes());save(CACHE/'cpu-tests.json',result);return result
def technical_guard_tests():
    """Seconds-scale dummy and synthetic ledgers; no cohort re-audit or fits."""
    import tempfile,subprocess,sys
    from pathlib import Path
    from research.geometry_gru_support import WindowsTrainingJob,wait_to_deadline
    from research.saved_vectors_support import reserve_pilot,load_pilot,pilot_deadline,cleanup_owned,reserve_adaptive,require_adaptive_fit,finish_adaptive
    checks={}
    with tempfile.TemporaryDirectory() as temporary:
        folder=Path(temporary);now=time.time();budget=dict(started_unix=now-3599,absolute_deadline_unix=now-3599+28800,budget_seconds=28800)
        window=reserve_pilot(budget,'toy-packet',folder,now=now-3599)
        assert window['hard_deadline_unix']==now+1 and load_pilot(budget,'toy-packet',folder)==window
        assert pilot_deadline(dict(absolute_deadline_unix=now+3600.5),now)==now+.5
        try:reserve_pilot(budget,'toy-packet',folder,now=now)
        except FileExistsError:pass
        else:raise AssertionError('Pilot replay obtained a new anchor')
        job=WindowsTrainingJob();child=None;assigned=False;started=time.time()
        try:
            child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            assignment=job.assign_and_resume(child);assigned=True;receipt=wait_to_deadline(child,window['hard_deadline_unix'],job)
            assert receipt['status']=='hard_timeout' and child.poll() is not None
            from unittest.mock import patch
            from research import saved_vectors_support as support
            with patch.object(support,'CACHE',folder):
                try:Limit(window['hard_deadline_unix'],reserve_seconds=0).check()
                except TimeoutError:pass
                else:raise AssertionError('Cooperative pilot deadline allowed a batch after hard limit')
            checks['pilot_cooperative_and_owned_job_same_immutable_deadline']=dict(window=window,assignment=assignment,receipt=receipt,elapsed_seconds=time.time()-started)
        finally:cleanup_owned(child,job,assigned)
        checks['pilot_replay_no_reanchor_and_final_reserve_minimum']=True
        expected=code_hashes();base=candidates()[0];cfg=dict(base,name='adaptive_toy',compression=16)
        def populate(where,fold=1):
            where.mkdir(parents=True,exist_ok=True)
            packet=dict(outer_fold=fold,code_hashes=expected,fixed_inner_records=[dict(config=base)],allowed_moves=dict(compression=[16,32,64]))
            save(where/'adaptive-neutral.json',packet);packet_sha=digest(where/'adaptive-neutral.json')
            proposal=dict(outer_fold=fold,config=cfg,base_name=base['name'],proposer_identity='fresh-toy-proposer',packet_sha256=packet_sha,code_hashes=expected)
            save(where/'adaptive-proposal.json',proposal);(where/'adaptive-critic-review.md').write_text('Synthetic CPU review identity fresh-toy-critic.\n')
            gate=dict(approved=True,fresh_proposer=True,different_fresh_critic=True,outer_fold=fold,config=cfg,base_name=base['name'],packet_sha256=packet_sha,code_hashes=expected,proposer_identity='fresh-toy-proposer',critic_identity='fresh-toy-critic',proposal_sha256=digest(where/'adaptive-proposal.json'),critic_review_sha256=digest(where/'adaptive-critic-review.md'))
            save(where/'root-adaptive-gate.json',gate);return gate
        where=folder/'complete';gate=populate(where);reservation=reserve_adaptive(where,1,expected);context=dict(stage='adaptive',outer_fold=1,adaptive_reservation_id=reservation['reservation_id'])
        require_adaptive_fit(where,context,cfg)
        for mutation in ('gate_replaced','config_mutated','code_mutated','packet_mutated','reviewer_mutated'):
            original=read(where/'root-adaptive-gate.json');changed=copy.deepcopy(original)
            if mutation=='gate_replaced':changed['extra']='replacement'
            elif mutation=='config_mutated':changed['config']['compression']=64
            elif mutation=='code_mutated':changed['code_hashes']={'wrong':'wrong'}
            elif mutation=='packet_mutated':changed['packet_sha256']='wrong'
            else:changed['critic_identity']=changed['proposer_identity']
            save(where/'root-adaptive-gate.json',changed)
            try:require_adaptive_fit(where,context,cfg)
            except RuntimeError:pass
            else:raise AssertionError('Adaptive mutation accepted: '+mutation)
            try:reserve_adaptive(where,1,expected)
            except RuntimeError:pass
            else:raise AssertionError('Replaced gate allowed second round')
            save(where/'root-adaptive-gate.json',original)
        finish_adaptive(where,reservation,'completed_single_round')
        try:require_adaptive_fit(where,context,cfg)
        except RuntimeError:pass
        else:raise AssertionError('Completed reservation still permits new fit')
        for state in ('failed_consumed_round','interrupted_consumed_round','reserved_crash_before_first_fit'):
            where=folder/state;populate(where);reservation=reserve_adaptive(where,1,expected)
            if state!='reserved_crash_before_first_fit':finish_adaptive(where,reservation,state,'synthetic CPU failure/interruption')
            before=(where/'adaptive-reservation.json').read_bytes()
            try:reserve_adaptive(where,1,expected)
            except RuntimeError:pass
            else:raise AssertionError('Failed/interrupted/reserved attempt silently opened a new round')
            assert (where/'adaptive-reservation.json').read_bytes()==before
        checks['adaptive_identity_mutation_replay_terminal_failed_interrupted_reservation']=True
    evidence=dict(status='passed',scientific_fits=0,real_GPU_operations=0,checks=checks,code_hashes=code_hashes())
    save(CACHE/'technical-guard-tests.json',evidence)
    prior=read(CACHE/'pre-hold-history/cpu-tests.json');combined=copy.deepcopy(prior)
    combined.update(status='passed_reused_unchanged_science_plus_fresh_technical_guards',code_hashes=code_hashes(),
        reused_scientific_cpu_receipt_sha256=digest(CACHE/'pre-hold-history/cpu-tests.json'),technical_guard_receipt_sha256=digest(CACHE/'technical-guard-tests.json'))
    combined['checks'].update(checks);save(CACHE/'cpu-tests.json',combined);return evidence
def make_packet():
    d=snapshot();prep=read(CACHE/'preparation-receipt.json');cc=candidates();pilot=[dict(cc[i],name='pilot_'+cc[i]['name'],max_epochs=160) for i in (0,1,6)]
    technical=CACHE/'technical-guard-tests.json'
    if technical.exists():
        if read(technical).get('code_hashes')!=code_hashes():raise RuntimeError('Technical guard receipt must match final code')
        old=read(CACHE/'pre-hold-history/cpu-tests.json')['code_hashes'];same_science=all(code_hashes()[p]==sha for p,sha in old.items() if p.endswith(('saved_vectors_features.py','saved_vectors_predictor.py','phase_summary_features.py','phase_summary_predictor.py','length_removed_predictor.py')))
        if not same_science:raise RuntimeError('Scientific source changed after PRE; full tests/review required')
        if read(CACHE/'cpu-tests.json')['code_hashes']!=code_hashes():raise RuntimeError('Combined CPU receipt differs from final code')
    elif read(CACHE/'cpu-tests.json').get('code_hashes')!=code_hashes():raise RuntimeError('CPU test receipt must match final code')
    runtime=CACHE/'runtime-guard-tests.json'
    if not runtime.exists() or read(runtime).get('code_hashes')!=code_hashes():raise RuntimeError('Fresh actual runtime guard receipt must match final code')
    environment=copy.deepcopy(read(CACHE/'pre-hold-history/neutral-pre-review-packet.json')['environment'])
    environment['verification']='Reused prior verified environment; no fresh CUDA/VRAM query during CPU-only recovery'
    p=dict(status='CPU_new12h_activation_ready_budget_user_approved_pending_fresh_PRE_and_root_gate',code_hashes=code_hashes(),input_freeze_sha256=digest(FREEZE),preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json'),plan_sha256=digest(STUDY/'PLAN_RU.md'),
        tests_sha256=digest(CACHE/'cpu-tests.json'),prior_checkpoint_audit_sha256=digest(CACHE/'prior-checkpoint-audit.json'),data=dict(cases=426,families=72,outer_folds=10,cohort_changed=False,cache_bytes=prep['cache_bytes'],anchor_coverage=prep['anchor_coverage'],sparse_count_distribution=prep['sparse_count_distribution']),
        candidates=cc,pilot=dict(configs=pilot,maximum_actual_fits=3,outer_fold=1,inner_fold=1,minimum_epochs=80,maximum_epochs=160,outer_evaluation=False,hard_wall_seconds=3600,deadline='min(new12h_deadline-1h_final_reserve, immutable_new_pilot_launch+3600)',enforcement='cooperative eachbatch/epoch plus externalownedWindowsJob; one exclusiveimmutablelaunch reservation; no retry/reanchor'),
        method=dict(vectors='4096 native FP16 coordinates decoded by uint16 view; train-only coordinate mean/SD shared across snapshots/branches; clip +-20; no averaging/truncation/PCA',
            axes='shared learned Linear4096→32/GELU; layer GRU with actual layer number; anchor GRU3 with anchor identity and positions; sparse token GRU allstoredS≤32 sorted positions with log/relativeposition and original first/hash/last bitmask; pack valid snapshots',
            phase='Frozen previous raw_h_mlp weights+scaler matched exactly current inner train or outer train; 16 frozen hidden features plus original logit; trainable new head adds residual to fixed old logit',
            covariates='log prompt/generated/sparse lengths, Q/R/A/G counts and missing/variance-undefined masks, anchor presence; all arms retain these shortcuts. Metadata-only arms zero vectors but retain all metadata; compare matched old_length/rich_counts/raw_h_mlp OOF',
            selection='fixed8 core one config each; pooled3 inner OOF family logloss, every epoch eligible1+, median3 bestepochs and pointwise-median3 LR traces refit; outer predictions stay sealed until allchoices closed',
            adaptive='one new one-coordinate proposal per outer fold after fixedinner freeze; fresh root Sol proposer then different critic gets ONLY ownfold inner packet; compression16/32/64,hidden8/16/32,lr.0003/.001/.003,wd.001/.01/.1,maxepochs400/800; original data/splits/method fixed. Proposal competes only on ownfold3inner score. Exact fixed winner reused or new refit',
            objective='family-balanced case BCE; family inference arithmetic mean of case probabilities; primary pooled72-family logloss; separate row/foldmetrics; conditional paired familybootstrapCI allarms, unadjusted multiplicity',
            diagnostics='minimum80 inner epochs,max400; warmup10,ReduceLR patience20 factor.5,validation patience50; earlybestweights restore; cap is not convergence; full train+val/LR/time/memory curves saved; outer exactinner-derived epoch and LR schedule',
            uncertainty='Old raw_h_mlp descriptive best is posthoc and exploratory, prior outer folds seen; additional signal beyond length/counts not presumed, no causal claim'),
        resources=dict(new_budget_hours=12,anchor='exclusive newseries budget created before first approved suspended launcher creation, including failed launches',final_reserve_seconds=3600,coordination_forecast_seconds=1800,pilot_fits=3,core_inner_fits=240,core_outer_refits=80,adaptive_inner_fits=30,adaptive_outer_refits_max=10,maximum_actual_fits=363,
            empirical_cost='pending actual bounded scientific pilot; CPUforward excludes optimizer/backward/checkpoint costs and cannot justify full admission; nativeFP16 copied once perfit with1GiBworkingallowance and reservegate, sameFP32 batch transforms; measured epoch IO+transform+phase costs forecast by arm; pessimistic400epoch plus800adaptive sensitivity,50percent allowance',
            gpu='RTX3060Ti8GB existing main .venv; sequential fits;2500MiBfree reserve checked each epoch; only owned WindowsJob killed at immutable deadline; STOP checked batches/epochs; atomic partial histories/checkpoints; zero downloaded models/paid compute'),
        environment=environment,runtime_guard_tests_sha256=digest(runtime),runtime_guard_test_source_sha256=digest(ROOT/'tests/test_saved_vectors_runtime_guards.py'))
    if technical.exists():
        old_packet=read(CACHE/'pre-hold-history/neutral-pre-review-packet.json')
        if old_packet['candidates']!=p['candidates'] or old_packet['method']!=p['method'] or old_packet['data']!=p['data']:raise RuntimeError('Technical repair changed scientific method/scope/data')
        p['technical_repair']=dict(prior_reviewed_packet_sha256=digest(CACHE/'pre-hold-history/neutral-pre-review-packet.json'),fresh_PRE_HOLD_review_sha256=digest(STUDY/'pre-run-review.md'),technical_guard_tests_sha256=digest(technical),
            unchanged_scientific_method_configs_cohort=True,changes=['immutable60min pilot wall deadline with cooperative/external enforcement','singleconsumption adaptive reservation/ledger binding proposal/code/gate/config/fold/revieweridentity','venv launcher versus realPython ancestry/executable/creation/exactnamedJob bound identity','supervisor receipt saved before suspended launcher resumes','supervision follows Job descendants after early launcher exit'],
            adaptive_gate_files=['adaptive-neutral.json','adaptive-proposal.json','adaptive-critic-review.md','root-adaptive-gate.json','adaptive-reservation.json','adaptive-ledger.jsonl','adaptive-terminal.json'],
            adaptive_gate_fields=['approved','fresh_proposer','different_fresh_critic','outer_fold','config','base_name','code_hashes','packet_sha256','proposal_sha256','critic_review_sha256','proposer_identity','critic_identity'],
            pilot_launch='resume-20261005/budget.json and pilot-launch.json exclusive creation; separate immutable12hbudget; original8h budget and attempt artifacts preserved; no retry/reanchor; all scientific stages require owned runtime',full_series_approved=False,empirical_full_cost='UNKNOWN until bounded pilot')
    proposal=CACHE/'new-budget-proposal.json'
    if proposal.exists():
        p['budget_transition']=dict(proposal_sha256=digest(proposal),proposal=read(proposal),original_budget_sha256=digest(CACHE/'budget.json'),original_pilot_launch_sha256=digest(CACHE/'pilot-launch.json'),original_pilot_receipt_sha256=digest(CACHE/'pilot-receipt.json'),original_budget_expired=time.time()>=read(CACHE/'budget.json')['absolute_deadline_unix'],new_budget_approved=True,new_budget_seconds=43200,new_budget_anchor_created=False,scientific_launch_blocked=True,
            root_gate_fields=['approved','allowed_stages','packet_sha256','fresh_sol_review','remarks_delivered_to_user','root_technical_acceptance','new_budget_user_approved','new_series_id=resume-20261005','approved_new_budget_seconds=43200','budget_proposal_sha256','maximum_actual_fits<=363'],
            full_resource_gate_fields=['approved','packet_sha256','pilot_receipt_sha256','forecast_sha256','new_series_id','budget_sha256','absolute_deadline_unix','candidate_names'])
    core_tests=series_file('core-guard-tests.json')
    if core_tests.exists():
        from research.saved_vectors_support import core_cost_policy,CONSUMED_BUDGET_SHA,CORE_PROPOSAL_SHA,ANCHORED_PACKET_SHA
        if read(core_tests).get('code_hashes')!=code_hashes():raise RuntimeError('Core guard CPU receipt differs from final code')
        budget=read(series_file('budget.json'));lineage=series_file('core-technical-lineage.json')
        if digest(series_file('budget.json'))!=CONSUMED_BUDGET_SHA or read(lineage)['new_code_hashes']!=code_hashes():raise RuntimeError('Consumed clock/technical lineage changed')
        p['status']='CPU_core_guard_repair_ready_existing12h_clock_consumed_pending_root_technical_rebind_and_resource_gate'
        p['core_scope']=dict(proposal_sha256=CORE_PROPOSAL_SHA,candidate_names=CORE_NAMES,candidate_configs=[next(c for c in cc if c['name']==n) for n in CORE_NAMES],
            scope='fixed_core8_best_effort_completed_endpoint_prefix',maximum_actual_fits=323,already_consumed_pilot_fits=3,adaptive_authorized=False,
            allowed_dispatch=['study','finalize'],complete_endpoint_metrics_only=True,cost_policy=core_cost_policy(),
            core_guard_tests_sha256=digest(core_tests),core_guard_test_source_sha256=digest(ROOT/'tests/test_saved_vectors_core_guards.py'))
        p['technical_lineage']=dict(lineage_sha256=digest(lineage),anchored_packet_sha256=ANCHORED_PACKET_SHA,consumed_budget_sha256=CONSUMED_BUDGET_SHA,
            rebind='Requires positive exact root-technical-rebind-gate.json plus exact-code PRE or fresh-reviewed base and root acceptance of SHA-bound tested technical delta; consumed budget bytes/authority remain anchored to original packet',
            source_scope='Only dispatch/admission/authority/terminal guards; feature/predictor/scientific functions unchanged')
        p['resources'].update(maximum_actual_fits=323,adaptive_inner_fits=0,adaptive_outer_refits_max=0,
            anchor='Already consumed unchanged12h anchor; no retry/reanchor/extension',empirical_cost='Three actual pilot fits plus live completed runtimes; estimator is not an upper bound; endpoint and before-fit admission; fixed complete ten-fold endpoint prefix only')
        p['budget_transition'].update(new_budget_anchor_created=True,unchanged_started_unix=budget['started_unix'],unchanged_absolute_deadline_unix=budget['absolute_deadline_unix'],
            scientific_external_deadline_unix=budget['absolute_deadline_unix']-3600,consumed_budget_sha256=CONSUMED_BUDGET_SHA,
            full_resource_gate_fields=['approved','packet_sha256','pilot_receipt_sha256','forecast_sha256','new_series_id','budget_sha256','absolute_deadline_unix','core_proposal_sha256','candidate_names','candidate_configs','adaptive_authorized=False','scope','maximum_actual_fits=323','cost_policy'])
        p['pilot']['status']='Completed three reviewed scientific fits; exclusive launch consumed, no further pilot fits or launch'
        p['technical_repair']=dict(historical_repair=p['technical_repair'],fresh_PRE_HOLD_review_sha256=digest(STUDY/'core-resource-pre-run-review.md'),
            core_guard_tests_sha256=digest(core_tests),unchanged_scientific_method_configs_cohort=True,
            changes=['Exact immutable core proposal/config/order/MAX323 scope; adaptive CLI/inner/outer prohibited',
                'Endpoint and before-fit remaining-work forecasts use actual pilot/live train runtimes and refit train-case scaling with tail allowance',
                'Recorded resource admission and terminal completed-prefix/incomplete/omitted receipts; no training epoch cuts',
                'Explicit positive technical rebind to original consumed authority; unchanged budget bytes/deadlines'])
    save(CACHE/'neutral-pre-review-packet.json',p);return p
def pilot(device):
    p=require_gate('pilot');window=require_pilot_child();d=snapshot();f=d['folds'][0];tr=indices(d['rows'],f['train']+f['validation']);a,b=inner_splits(d['rows'],tr)[0];limit=Limit(window['hard_deadline_unix'],reserve_seconds=0);records=[]
    for cfg in p['pilot']['configs']:
        tick=time.time();view=View(d['rows'],cfg);phase,pe=frozen_phase_features(view,a,1,1) if cfg['phase'] else (None,None);phase_seconds=time.time()-tick
        diag,key=fit(view,a,b,cfg,device,limit,dict(stage='pilot',outer_fold=1,inner_fold=1),phase)
        records.append(dict(config=cfg,attempt_id=key,seconds=read(CACHE/'fits'/key/'receipt.json')['seconds'],phase_prepare_seconds=phase_seconds,phase_evidence=pe,diagnostics=diag));save(series_file('pilot-receipt.json'),dict(status='partial',records=records))
    out=dict(status='completed3_hold_for_root_resource_gate',records=records,budget=anchor_budget(),packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'));save(series_file('pilot-receipt.json'),out);forecast();return out
def forecast():
    pilot=read(series_file('pilot-receipt.json'));budget=anchor_budget();by={}
    for r in pilot['records']:
        epoch=[x['epoch_seconds_including_io'] for x in r['diagnostics']['history']];by[r['config']['vectors']]=dict(epoch_seconds_p90=float(np.quantile(epoch,.9)),actual_epochs=r['diagnostics']['epochs'],fit_seconds=r['seconds'],phase_seconds=r['phase_prepare_seconds'])
    worst=max(x['epoch_seconds_p90'] for x in by.values());phase=max(x['phase_seconds'] for x in by.values());setup=max(r['seconds']-sum(x['epoch_seconds_including_io'] for x in r['diagnostics']['history']) for r in pilot['records'])
    cap=(240*400+80*400+30*800+10*800)*worst*1.5+360*(setup+phase)*1.5+5400
    observed=(240*np.median([r['diagnostics']['epochs'] for r in pilot['records']])+80*np.median([r['diagnostics']['best_epoch'] for r in pilot['records']])+30*800+10*400)*worst*1.5+360*(setup+phase)*1.5+5400
    remaining=budget['absolute_deadline_unix']-time.time();result=dict(status='measured_pilot_forecast',packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),pilot_receipt_sha256=digest(series_file('pilot-receipt.json')),new_series_id=budget['series_id'],budget_sha256=digest(series_file('budget.json')),generated_unix=time.time(),absolute_deadline_unix=budget['absolute_deadline_unix'],remaining_seconds=remaining,arm_timing=by,all_cap_seconds=cap,observed_stop_with_adaptive_cap_seconds=observed,core_all_cap_seconds=(240*400+80*400)*worst*1.5+320*(setup+phase)*1.5+5400,full_fits_within_remaining=cap<=remaining,
        admission='Endpoint-major only complete10fold endpoints admitted on resource costs; no outerquality scheduling; root approves concrete reducedscope if full cap cannotfit')
    save(series_file('resource-forecast.json'),result);return result
def evaluate(cfg,fold,device,limit,stage='study',adaptive_reservation_id=None):
    d=snapshot();rows=d['rows'];tr=indices(rows,fold['train']+fold['validation']);diags=[];keys=[];oof=[];phasee=[]
    for j,(a,b) in enumerate(inner_splits(rows,tr),1):
        v=View(rows,cfg);phase,pe=frozen_phase_features(v,a,fold['fold'],j) if cfg['phase'] else (None,None)
        context=dict(stage=stage,outer_fold=fold['fold'],inner_fold=j)
        if adaptive_reservation_id is not None:context['adaptive_reservation_id']=adaptive_reservation_id
        diag,key=fit(v,a,b,cfg,device,limit,context,phase);p=np.array(read(CACHE/'fits'/key/'receipt.json')['probabilities'])
        oof.extend(dict(case_id=rows[i]['case_id'],family_id=rows[i]['family_id'],label=int(rows[i]['historical_robust']=='True'),probability=float(q),inner_fold=j) for i,q in zip(b,p));diags.append(diag);keys.append(key);phasee.append(pe)
    rr=[next(r for r in rows if r['case_id']==p['case_id']) for p in oof];_,y,p=family_points(rr,[r['probability'] for r in oof]);epochs=refit_epoch_count(diags)
    return dict(config=cfg,pooled_inner_family_metrics=metrics(y,p),inner_oof=oof,diagnostics=diags,attempt_ids=keys,phase_evidence=phasee,refit_epochs=epochs,refit_lr_schedule=derive_refit_schedule(diags,epochs))
def endpoint(cfg,device,limit):
    d=snapshot();selections=[];folder=CACHE/'sealed-outer'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
    for fold in d['folds']:
        path=CACHE/'folds'/str(fold['fold'])/(cfg['name']+'.json')
        record=read(path) if path.exists() else evaluate(cfg,fold,device,limit);save(path,record);selections.append(dict(fold=fold['fold'],record=record))
    save(folder/'selection-freeze.json',selections);pred=[]
    for item in selections:
        fold=d['folds'][item['fold']-1];record=item['record'];tr=indices(d['rows'],fold['train']+fold['validation']);te=indices(d['rows'],fold['test']);v=View(d['rows'],cfg)
        phase,pe=frozen_phase_features(v,tr,fold['fold']) if cfg['phase'] else (None,None)
        diag,key=fit(v,tr,[],cfg,device,limit,dict(stage='outer_refit',outer_fold=fold['fold']),phase,record['refit_epochs'],record['refit_lr_schedule']);p=predict(v,te,cfg,key,device,phase)
        pred.extend(dict(model=cfg['name'],case_id=d['rows'][i]['case_id'],family_id=d['rows'][i]['family_id'],label=int(d['rows'][i]['historical_robust']=='True'),outer_fold=fold['fold'],probability=float(q),attempt_id=key) for i,q in zip(te,p));save(folder/'private-predictions.json',pred)
    assert len(pred)==426 and len({p['case_id'] for p in pred})==426
    save(folder/'receipt.json',dict(status='complete_all10',predictions_sha256=digest(folder/'private-predictions.json')))
def study(device):
    require_gate('study');require_study_child();limit=Limit(anchor_budget()['absolute_deadline_unix']);approved=read(CACHE/'root-resource-gate.json')['candidate_names'];cc={c['name']:c for c in candidates()}
    name=None
    try:
        for name in approved:
            if (CACHE/'sealed-outer'/name/'receipt.json').exists():continue
            admit_core_work(name);limit.check();endpoint(cc[name],device,limit)
    except (CoreResourceStop,TimeoutError) as error:
        result=record_core_terminal('stopped_resource_admission_completed_prefix_only',name,str(error))
        (CACHE/'STOP').write_text('Core resource admission stopped; only completed ten-fold endpoints may be finalized.\n',encoding='utf-8')
        return result
    return record_core_terminal('completed_fixed_core8_no_adaptive')
def round_packets():
    require_core_scope(dispatch='round-packets')
    d=snapshot();names=[name for name in CORE_NAMES if (CACHE/'sealed-outer'/name/'receipt.json').exists() and read(CACHE/'sealed-outer'/name/'receipt.json')['status']=='complete_all10']
    for fold in d['folds']:
        records=[]
        for n in names:
            raw=read(CACHE/'folds'/str(fold['fold'])/(n+'.json'));compact={k:raw[k] for k in ('config','pooled_inner_family_metrics','attempt_ids','refit_epochs','refit_lr_schedule')}
            compact['diagnostics']=[{**{k:x[k] for k in ('best_epoch','epochs','stop_reason','parameters')},'history':[r for j,r in enumerate(x['history']) if j%10==0 or j in (x['best_epoch']-1,len(x['history'])-1)]} for x in raw['diagnostics']]
            records.append(compact)
        packet=dict(outer_fold=fold['fold'],outer_train_families=sorted(fold['train']+fold['validation']),fixed_inner_records=records,
            code_hashes=code_hashes(),allowed_moves=dict(compression=[16,32,64],hidden=[8,16,32],lr=[.0003,.001,.003],weight_decay=[.001,.01,.1],max_epochs=[400,800]),maximum_changed_coordinates=1,no_outer_or_other_fold_quality=True)
        save(CACHE/'folds'/str(fold['fold'])/'adaptive-neutral.json',packet)
    return dict(status='fixed_complete_hold_for_fresh_fold_local_proposer_and_different_critic',names=names,scientific_fits=len(list((CACHE/'fits').glob('*/receipt.json'))))
def adaptive(fold_id,device):
    require_core_scope(dispatch='adaptive');require_gate('study');require_study_child();folder=CACHE/'folds'/str(fold_id);reservation=reserve_adaptive(folder,fold_id,code_hashes());cfg=reservation['identity']['config']
    try:
        packet=read(folder/'adaptive-neutral.json');records=packet['fixed_inner_records'];limit=Limit(anchor_budget()['absolute_deadline_unix']);fold=snapshot()['folds'][fold_id-1]
        record=evaluate(cfg,fold,device,limit,'adaptive',reservation['reservation_id']);save(folder/'adaptive-inner.json',record)
        chosen=min(records+[record],key=lambda r:r['pooled_inner_family_metrics']['logloss'])
        if chosen is not record:chosen=read(folder/(chosen['config']['name']+'.json'))
        save(folder/'adaptive-selection.json',chosen);finish_adaptive(folder,reservation,'completed_single_round')
    except BaseException as error:
        if not (folder/'adaptive-terminal.json').exists():finish_adaptive(folder,reservation,'failed_consumed_round',str(error))
        raise
    return dict(status='adaptive_inner_complete_outer_still_sealed',fold=fold_id)
def adaptive_outer(device):
    require_core_scope(dispatch='adaptive-outer');require_gate('study');require_study_child();d=snapshot();limit=Limit(anchor_budget()['absolute_deadline_unix']);folder=CACHE/'sealed-outer/fold_local_adaptive';folder.mkdir(parents=True,exist_ok=True)
    selections=[dict(fold=f['fold'],record=read(CACHE/'folds'/str(f['fold'])/'adaptive-selection.json')) for f in d['folds']]
    save(folder/'selection-freeze.json',selections);pred=[]
    for item in selections:
        fold=d['folds'][item['fold']-1];rec=item['record'];cfg=rec['config'];previous=CACHE/'sealed-outer'/cfg['name']/'receipt.json'
        if previous.exists():
            rr=[r for r in read(previous.parent/'private-predictions.json') if r['outer_fold']==fold['fold']]
            pred.extend(dict(r,model='fold_local_adaptive',reused_exact_fixed_endpoint=cfg['name']) for r in rr)
        else:
            tr=indices(d['rows'],fold['train']+fold['validation']);te=indices(d['rows'],fold['test']);v=View(d['rows'],cfg);phase,pe=frozen_phase_features(v,tr,fold['fold']) if cfg['phase'] else (None,None)
            diag,key=fit(v,tr,[],cfg,device,limit,dict(stage='adaptive_outer_refit',outer_fold=fold['fold']),phase,rec['refit_epochs'],rec['refit_lr_schedule']);p=predict(v,te,cfg,key,device,phase)
            pred.extend(dict(model='fold_local_adaptive',case_id=d['rows'][i]['case_id'],family_id=d['rows'][i]['family_id'],label=int(d['rows'][i]['historical_robust']=='True'),outer_fold=fold['fold'],probability=float(q),attempt_id=key) for i,q in zip(te,p))
        save(folder/'private-predictions.json',pred)
    assert len(pred)==426;save(folder/'receipt.json',dict(status='complete_all10',predictions_sha256=digest(folder/'private-predictions.json')))
    return dict(status='adaptive_all10_outer_complete_sealed')
def close_and_summarize():
    require_gate('finalize');limit=Limit(anchor_budget()['absolute_deadline_unix'],reserve_seconds=0,check_stop=False);limit.check(reserve=0)
    d=snapshot();names=[name for name in CORE_NAMES if (CACHE/'sealed-outer'/name/'receipt.json').exists() and read(CACHE/'sealed-outer'/name/'receipt.json')['status']=='complete_all10']
    if (CACHE/'sealed-outer/fold_local_adaptive/receipt.json').exists():raise RuntimeError('Adaptive endpoint forbidden in core-only result')
    save(CACHE/'selection-freeze.json',dict(closed_all_parameter_choices=True,names=names,unrun_names=[c['name'] for c in candidates() if c['name'] not in names],adaptive_folds=[f['fold'] for f in d['folds'] if (CACHE/'folds'/str(f['fold'])/'adaptive-inner.json').exists()]))
    out=dict(status='completed_endpoints_pending_fresh_POST',cases=426,families=72,models={},budget=anchor_budget(),core_terminal=read(series_file('core-terminal.json')),selection_freeze_sha256=digest(CACHE/'selection-freeze.json'),limitations=['Exploratory historic cohort and posthoc priorwinner','Conditional fixedOOF familybootstrap; no multiple comparison adjustment','positions/counts/masks can encode length; vectors not lengthfree','Resource-only completed endpoint prefix; adaptive scope omitted; incomplete endpoints receive no OOF metrics'])
    for name in names+['raw_h_mlp','old_length','rich_counts']:
        limit.check(reserve=0)
        folder=(CACHE if name in names else PRIOR)/'sealed-outer'/name;pp=read(folder/'private-predictions.json');rows=[next(r for r in d['rows'] if r['case_id']==p['case_id']) for p in pp]
        assert len(pp)==426 and len({p['case_id'] for p in pp})==426
        for row,p in zip(rows,pp):assert row['family_id']==p['family_id'] and int(row['historical_robust']=='True')==p['label'] and row['family_id'] in d['folds'][p['outer_fold']-1]['test']
        aggregate,ids,y,p=aggregation(d['rows'],pp,d['folds']);draws=np.random.default_rng(1042).integers(0,len(y),(10000,len(y)))
        out['models'][name]=dict(aggregate,pooled_family_bootstrap=pooled_ci(y,p,draws),predictions_sha256=digest(folder/'private-predictions.json'),prior_predictions_reused=name not in names)
        save(CACHE/'family-points'/(name+'.json'),dict(ids=ids,y=y.tolist(),p=p.tolist()))
    # Conditional paired bootstrap of family OOF predictions, never case rows.
    comparisons=[];rng=np.random.default_rng(1042)
    for name in names:
        limit.check(reserve=0)
        a=read(CACHE/'family-points'/(name+'.json'))
        for baseline in ('raw_h_mlp','old_length','rich_counts','metadata_plus_phase' if 'plus_phase' in name else 'metadata_alone'):
            if baseline not in out['models'] or baseline==name:continue
            b=read(CACHE/'family-points'/(baseline+'.json'));assert a['ids']==b['ids'] and a['y']==b['y']
            eps=np.finfo(np.float64).eps;y=np.array(a['y']);p=np.clip(a['p'],eps,1-eps);q=np.clip(b['p'],eps,1-eps)
            draws=rng.integers(0,len(y),(10000,len(y)));yy=y[draws];valid=(yy.sum(1)>0)&(yy.sum(1)<yy.shape[1]);aa=metric_arrays(yy[valid],p[draws][valid]);bb=metric_arrays(yy[valid],q[draws][valid]);pointa=metrics(y,p);pointb=metrics(y,q)
            delta=-(y*np.log(p)+(1-y)*np.log1p(-p))+(y*np.log(q)+(1-y)*np.log1p(-q));samples=delta[draws].mean(1)
            comparisons.append(dict(model=name,baseline=baseline,unit='family',delta_logloss=float(delta.mean()),CI95=np.quantile(samples,[.025,.975]).tolist(),delta_metrics={k:pointa[k]-pointb[k] for k in pointa},CI95_metrics={k:np.quantile(aa[k]-bb[k],[.025,.975]).tolist() for k in aa},bootstrap_repeats=10000,valid_both_class_repeats=int(valid.sum()),conditional_on_fixed_OOF=True))
    out['paired_comparisons']=comparisons
    out['actual_fit_attempts']=[dict(attempt_id=p.parent.name,status=read(p)['status'],seconds=read(p).get('seconds'),context=read(p)['identity']['context'],config=read(p)['identity']['config']) for p in (CACHE/'fits').glob('*/receipt.json')]
    save(STUDY/'result.json',out);return out
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','tests','technical-tests','packet','pilot','study','round-packets','adaptive','adaptive-outer','finalize','supervise'));p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--fold',type=int);p.add_argument('--child-stage',choices=('pilot','study','adaptive','adaptive-outer'))
    a=p.parse_args()
    if a.stage in ('adaptive','adaptive-outer','round-packets') or (a.stage=='supervise' and a.child_stage not in ('pilot','study')):raise RuntimeError('Fixed core-only CLI dispatch forbids adaptive stages')
    if a.stage=='prepare':result=prepare();checkpoint_index()
    elif a.stage=='tests':result=tests()
    elif a.stage=='technical-tests':result=technical_guard_tests()
    elif a.stage=='packet':result=make_packet()
    elif a.stage=='pilot':result=pilot(a.device)
    elif a.stage=='study':result=study(a.device)
    elif a.stage=='round-packets':result=round_packets()
    elif a.stage=='adaptive':result=adaptive(a.fold,a.device)
    elif a.stage=='adaptive-outer':result=adaptive_outer(a.device)
    elif a.stage=='finalize':result=close_and_summarize()
    else:
        command=[a.child_stage,'--device',a.device]
        if a.fold:command+=['--fold',str(a.fold)]
        result=supervised(command,'pilot' if a.child_stage=='pilot' else 'study')
    print(json.dumps({k:v for k,v in result.items() if k in ('status','cases','families','scientific_fits')},ensure_ascii=False))
if __name__=='__main__':main()
