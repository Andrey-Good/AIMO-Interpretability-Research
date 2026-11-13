"""Prepare neutral evidence; gated bounded CPU search, grouped OOF, full refit/export."""
import argparse,json,os,shutil,subprocess,sys,time,zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from research.per_model_task_length__support import MODELS,DEEPSEEK,audit,sha,write
from research.per_model_task_length_predictor import fit,probability,family_weights

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'.runtime/per-model-task-length-v1'
PUBLIC=ROOT/'experiments/per-model-task-length-v1'
SEED=42
OOF_MODELS=[MODELS[0],MODELS[2],MODELS[4]]
STUDY_MODELS=[MODELS[0],MODELS[1],MODELS[2],MODELS[4]]
GRID=[dict(length='characters',hidden=h,lr=lr,weight_decay=.01,epochs=e)
      for h in (2,4,8) for lr in (.01,.03) for e in (100,300)]
FIXED=dict(length='characters',hidden=2,lr=.01,weight_decay=.01,epochs=100)
DEEP_FILES=['solution.py','phase_features.py','phase_predictor.py','artifacts/full-data.npz','artifacts/metadata.json']

def source_hashes():
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted((ROOT/'research').glob('per_model_task_length*.py'))}

def arrays(rows):
    return np.array([r['problem'] for r in rows],object),np.array([r['is_robust'] for r in rows],int),np.array([r['family_id'] for r in rows])

def folds(y,g,n,seed,require_classes=True):
    result=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,g))
    for tr,va in result:
        if set(g[tr]) & set(g[va]):raise ValueError('Family overlap')
        if require_classes and (len(set(y[tr]))!=2 or len(set(y[va]))!=2):raise ValueError('Class-incomplete fold')
    return result

def metrics(y,p,g):
    w=family_weights(g); correct=((p>=.5)==y)
    loss=-(y*np.log(np.clip(p,1e-12,1-1e-12))+(1-y)*np.log(np.clip(1-p,1e-12,1-1e-12)))
    recalls=[float(np.average(correct[y==c],weights=w[y==c])) for c in (0,1) if np.any(y==c)]
    return {'row_accuracy':float(correct.mean()),'family_weighted_accuracy':float(np.sum(w*correct)),
            'row_balanced_accuracy':float(np.mean([correct[y==c].mean() for c in (0,1)])) if len(set(y))==2 else None,
            'family_weighted_balanced_accuracy':float(np.mean(recalls)) if len(recalls)==2 else None,
            'row_logloss':float(loss.mean()),'family_weighted_logloss':float(np.sum(w*loss)),
            'rows':len(y),'families':len(set(g)),'class_counts':dict(Counter(str(v) for v in y))}

def intervals(y,p,g):
    # Conditional cluster bootstrap: predictions/models fixed, resample families only.
    rng=np.random.default_rng(4242);unique=np.unique(g);stats=[]
    for _ in range(2000):
        sampled=rng.choice(unique,len(unique),replace=True)
        indices=np.concatenate([np.flatnonzero(g==family) for family in sampled])
        newg=np.concatenate([np.full(np.sum(g==family),i) for i,family in enumerate(sampled)])
        stats.append(metrics(y[indices],p[indices],newg))
    return {key:{'conditional_95pct':[float(v) for v in np.quantile([s[key] for s in stats if s[key] is not None],[.025,.975])],
                 'valid_replicates':sum(s[key] is not None for s in stats)} for key in ('family_weighted_accuracy','family_weighted_balanced_accuracy','family_weighted_logloss')}

def prepare():
    a=audit(RUNTIME);data=json.loads((RUNTIME/'prepared-private.json').read_text(encoding='utf-8'))
    if a['conflicts']:raise ValueError('Unresolved identical-configuration label conflicts')
    feasibility={};private_folds={}
    for model in (MODELS[0],MODELS[4]):
        rows=[r for r in data['rows'] if r['model_id']==model];_,y,g=arrays(rows)
        outer=folds(y,g,3,SEED)
        feasibility[model]=[]
        private_folds[model]={'row_provenance':[r['provenance'] for r in rows],'split_group_ids':g.tolist(),
            'original_group_ids':[r['original_group_id'] for r in rows],'labels':y.tolist(),'outer':[]}
        for k,(tr,va) in enumerate(outer):
            inner=folds(y[tr],g[tr],2,100+k)
            feasibility[model].append({'outer_train_class_counts':np.bincount(y[tr],minlength=2).tolist(),
                'outer_test_class_counts':np.bincount(y[va],minlength=2).tolist(),
                'inner_class_counts':[{'train':np.bincount(y[tr][it],minlength=2).tolist(),'validation':np.bincount(y[tr][iv],minlength=2).tolist()} for it,iv in inner]})
            private_folds[model]['outer'].append({'train':tr.tolist(),'validation':va.tolist(),
                'inner':[{'train':tr[it].tolist(),'validation':tr[iv].tolist()} for it,iv in inner]})
        full_selection=folds(y,g,3,2026)
        private_folds[model]['full_selection']=[{'train':tr.tolist(),'validation':va.tolist()} for tr,va in full_selection]
    rows=[r for r in data['rows'] if r['model_id']==MODELS[2]];_,y,g=arrays(rows)
    fixedfolds=folds(y,g,2,SEED)
    private_folds[MODELS[2]]={'row_provenance':[r['provenance'] for r in rows],'split_group_ids':g.tolist(),
        'original_group_ids':[r['original_group_id'] for r in rows],'labels':y.tolist(),
        'outer':[{'train':tr.tolist(),'validation':va.tolist()} for tr,va in fixedfolds]}
    write(RUNTIME/'actual-folds-private.json',private_folds)
    deep={name:sha(ROOT/'solutions/deepseek-phase-q'/name) for name in DEEP_FILES}
    zip_path=ROOT/'.runtime/phase-q-submission-v1/deepseek-phase-q-full428-small.zip'
    expected='ec0afa86ab0ffe2efa2c07d7db039fb86974fb39e8af4f67cf81759434d8bfb2'
    if sha(zip_path)!=expected:raise ValueError('Retained DeepSeek ZIP identity mismatch')
    plan={'stage':'four_scalar_heads_and_retained_deepseek','allowed_training_model_ids':STUDY_MODELS,
        'allowed_oof_model_ids':OOF_MODELS,'seed':SEED,'init_seed_policy':'42 + outer fold; inner42 + fold; full42',
        'feature':'Exactly one scalar log1p(len(raw_problem)); raw Unicode character count including whitespace. Words alternative implemented but not searched or used.',
        'model_inputs':'Only scalar length. Separate heads by exact official model ID; reasoning effort ignored within head, labels preserved separately.',
        'grid':GRID,'fixed_sparse_config':FIXED,'threshold':.5,
        'nested_models':[MODELS[0],MODELS[4]],'outer_folds':3,'inner_folds':2,'full_selection_folds':3,
        'selection':'Maximize pooled INNER family-weighted accuracy at fixed threshold0.5. Exact ties: minimum INNER family-weighted logloss, then smaller hiddenwidth, shorter epochs, smaller LR, then gridindex. Outer labels excluded from scaling, fitting and selection. Final choice uses the same criterion in grouped CV on all labelled model rows after OOF, then all-row refit.',
        'olmo':'Preregistered fixed network; 2-fold descriptive OOF; no tuning and no architecture-best claim (only two negative families).',
        'skywork':'root_resolved_original_authorized_all_model_scope_fixed_preregistered_fullfit_only',
        'skywork_policy':'Exactly one fixed 1→2Tanh→1 NN fullfit on3labelled rows (2true/1false): sameFIXED config asOlmo, seed42, lr.01, wd.01,100epochs. No search/CV/OOF/heldoutqualityclaim (only1negativefamily). Synthetic serving/parity checks only.',
        'loss':'Full-batch AdamW BCE, each family total weight1; train-only weighted mean/SD floor1e-6; Tanh; no clipping, scheduler, early stop, dropout, embeddings, tokenizer or backbone.',
        'metrics':'Primary official-compatible unweighted row accuracy; split-cluster-weighted accuracy, balanced accuracy, logloss, per-effort diagnostics. Existing family_weighted fieldnames mean conservative analysis/split clusters, not proven original IDs. Mixed effort labels evaluated as individual rows with each cluster totalweight1; never coerce to one truth. Skywork no labelledqualityestimate.',
        'baselines':'OOF training majority probability, constant.5/coin expected accuracy.5. Majority threshold.5; train family weighted prevalence per fold.',
        'uncertainty':'2000 seeded family bootstrap conditional on fixed OOF fits and predictions; not tuning/initialization variability. Single-class BA bootstrap omitted counted. Very small N, no reliable generalization claim.',
        'curves':'Every training epoch family-weighted train BCE and accuracy retained, plus train-only mean/SD and zero-variance flag. Final-vs-earlier diagnostics are descriptive; fixed epochs selected only inside stated CV. Lowestloss/bestCVchoice is not evidence of convergence.',
        'resource':'CPU1 thread, noGPU/model/tokenizer downloads; search1800sec hardprocess watchdog; total3600sec inclrefit/export; cooperative each epoch; timeout/NaN stops experiment without export acceptance.',
        'split_group_policy':'Pinned manual audit of all36train-main texts:1Sudoku equivalent-illustration group,6explicit conservative numeric-template groups. Distinct originals/parameters remain original_group_id/text/labels; only splitting/lossweight/bootstrap clusters shared. No global numeric stripping.',
        'final_holdout':False,'data_scope':'All available exact-ID explicit boolean labelled rows for Qwen/Skywork/Olmo/GPT (12/3/9/37rows). NULL excluded, max_drop not feature/target. No val-sample/finaltest. DeepSeek historical predictor unchanged.',
        'publication':'Unified research ZIP covers all5officialmodelIDs:4newscalarheads+exactretainedDeepSeek. No upload/acceptance until independentPOST. Contains inferencecode and learnedweights only; no data/predictions/fold IDs/privateprompts/logs. No Gitwrite/push/browseraction; existing upload restriction remains.'}
    packet={'experiment_id':'per-model-task-length-v1','status':'PRE_READY_NO_FITS','plan':plan,'actual_data_audit':a,
            'actual_fold_feasibility':feasibility,'actual_private_fold_map_sha256':sha(RUNTIME/'actual-folds-private.json'),
            'manual_family_audit_sha256':sha(RUNTIME/'manual-family-audit-private.json'),
            'manual_family_audit':json.loads((RUNTIME/'manual-family-audit-private.json').read_text(encoding='utf-8')),
            'olmo_folds':[{'train':np.bincount(y[tr],minlength=2).tolist(),'test':np.bincount(y[va],minlength=2).tolist()} for tr,va in fixedfolds],
            'code_sha256':source_hashes(),'retained_deepseek_code_payload_sha256':deep,'retained_deepseek_zip_sha256':expected,
            'limitations':['Original IDs missing from train-main;36exacttexts corrected to28conservative source/template clusters aftermanualaudit. Agreement withcard28 does not prove sharedoriginalIDs for numericvariants. Residual hidden source/template dependence cannot beexcluded.',
                'train-main high effort documented in dataset card; getting-started README lists onlydefault/low/medium. Same pooled head supports any effort string.',
                'Older alias-model datasets not relabelled/aliased to official checkpoints; unlabeled full558 not assigned robustness.',
                'No predictor training or learned probability evaluation has run in preparation.']}
    write(RUNTIME/'pre-packet.json',packet)
    for path in (ROOT/'research').glob('per_model_task_length*.py'):
        target=RUNTIME/'source-snapshot'/path.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    write(PUBLIC/'result.json',{'experiment_id':packet['experiment_id'],'status':packet['status'],'coverage':a['coverage'],
                             'stage_model_ids':STUDY_MODELS,'oof_model_ids':OOF_MODELS,'skywork':'fixed_fullfit_only_no_quality_estimate','unified_submission_ready':False,
                             'new_learned_fits':0,'code_sha256':packet['code_sha256'],'pre_packet_sha256':sha(RUNTIME/'pre-packet.json'),'commit_created':False,'source_version':'SHA256 snapshot; Git read-only'})
    print(json.dumps({'packet':str(RUNTIME/'pre-packet.json'),'sha256':sha(RUNTIME/'pre-packet.json'),'allowed_training_model_ids':STUDY_MODELS,'skywork':'fixed_fullfit_only'}))

def choose_candidate(scores):
    if len(scores)!=len(GRID):raise ValueError('Missing candidates')
    if any(not np.isfinite(s['family_weighted_accuracy']) or not np.isfinite(s['family_weighted_logloss']) for s in scores):raise ValueError('Nonfinite selection metric')
    return min(range(len(GRID)),key=lambda i:(-scores[i]['family_weighted_accuracy'],scores[i]['family_weighted_logloss'],GRID[i]['hidden'],GRID[i]['epochs'],GRID[i]['lr'],i))

def select(problems,y,g,split_list,deadline,trace,stage):
    scores=[]
    for number,config in enumerate(GRID):
        predicted=np.full(len(y),np.nan)
        for fold,(tr,va) in enumerate(split_list):
            artifact=fit(problems[tr].tolist(),y[tr],g[tr],config,SEED+fold,deadline)
            predicted[va]=probability(artifact,problems[va].tolist())
            trace.append({'stage':stage,'candidate':number,'fold':fold,'artifact':artifact})
        if not np.isfinite(predicted).all():raise ValueError('Incomplete inner predictions')
        scores.append(metrics(y,predicted,g))
    chosen=choose_candidate(scores);return GRID[chosen],scores

def run(approved_sha):
    packet=json.loads((RUNTIME/'pre-packet.json').read_text(encoding='utf-8'))
    if sha(RUNTIME/'pre-packet.json')!=approved_sha or packet['code_sha256']!=source_hashes():raise ValueError('PRE binding mismatch')
    if packet['plan']['allowed_training_model_ids']!=STUDY_MODELS:raise ValueError('Training scope differs from reviewed stage')
    if packet['plan']['allowed_oof_model_ids']!=OOF_MODELS:raise ValueError('OOF scope differs from reviewed stage')
    if sha(RUNTIME/'actual-folds-private.json')!=packet['actual_private_fold_map_sha256']:raise ValueError('Prepared fold evidence changed')
    if sha(RUNTIME/'prepared-private.json')!=packet['actual_data_audit']['prepared_sha256']:raise ValueError('Data changed since PRE')
    start=time.monotonic();search_deadline=start+1800;overall_deadline=start+3600
    write(RUNTIME/'execution-stage.json',{'stage':'search'})
    data=json.loads((RUNTIME/'prepared-private.json').read_text(encoding='utf-8'))['rows']
    traces=[];oof=[];results={};choices={};artifacts={}
    for model in OOF_MODELS:
        rows=[r for r in data if r['model_id']==model];problems,y,g=arrays(rows)
        predicted=np.full(len(y),np.nan);baseline=np.full(len(y),np.nan)
        outer=folds(y,g,2 if model==MODELS[2] else 3,SEED)
        for k,(tr,va) in enumerate(outer):
            if model==MODELS[2]:config=FIXED
            else:config,_=select(problems[tr],y[tr],g[tr],folds(y[tr],g[tr],2,100+k),search_deadline,traces,model+':outer'+str(k))
            artifact=fit(problems[tr].tolist(),y[tr],g[tr],config,SEED+k,search_deadline)
            traces.append({'stage':model+':outerfit','fold':k,'artifact':artifact})
            predicted[va]=probability(artifact,problems[va].tolist())
            baseline[va]=float(np.average(y[tr],weights=family_weights(g[tr])))
            for i in va:oof.append({**rows[i],'fold_id':k,'probability':float(predicted[i]),'majority_probability':float(baseline[i]),'config':config})
        result={'oof':metrics(y,predicted,g),'baseline':metrics(y,baseline,g),'coin_expected_accuracy':.5,
                'conditional_family_bootstrap':intervals(y,predicted,g),
                'per_effort':{effort:metrics(y[mask],predicted[mask],g[mask]) for effort in sorted({r['reasoning_effort'] for r in rows}) for mask in [np.array([r['reasoning_effort']==effort for r in rows])]},
                'scope':'descriptive fixed-network OOF only' if model==MODELS[2] else 'nested grouped OOF'}
        if model==MODELS[2]:choices[model]=FIXED
        else:choices[model],scores=select(problems,y,g,folds(y,g,3,2026),search_deadline,traces,model+':fullselection');result['final_selection_inner_scores']=scores
        results[model]=result
        write(RUNTIME/'partial-diagnostics-private.json',{'traces':traces,'oof':oof,'results':results,'choices':choices})
    choices[MODELS[1]]=FIXED
    results[MODELS[1]]={'scope':'preregistered_fixed_fullfit_only_NO_HELD_OUT_QUALITY_ESTIMATE',
        'labelled_rows':3,'split_clusters':3,'class_counts':{'True':2,'False':1},'tuning_fits':0,'oof_fits':0,'held_out_metrics':None}
    if set(choices)!=set(STUDY_MODELS):raise ValueError('Unexpected full-refit model scope')
    write(RUNTIME/'execution-stage.json',{'stage':'refit_export'})
    for model,config in choices.items():
        rows=[r for r in data if r['model_id']==model];problems,y,g=arrays(rows)
        artifacts[model]=fit(problems.tolist(),y,g,config,SEED,overall_deadline)
    write(RUNTIME/'full-heads-private.json',artifacts)
    write(RUNTIME/'diagnostics-private.json',{'traces':traces,'oof':oof,'results':results,'choices':choices})
    export(artifacts,packet,overall_deadline)
    post={'experiment_id':'per-model-task-length-v1','status':'POST_READY_UNREVIEWED_ALL_MODELS','stage_model_ids':STUDY_MODELS,
          'oof_model_ids':OOF_MODELS,'skywork':'fixed_fullfit_only_NO_QUALITY_ESTIMATE','unified_submission_ready':False,
          'actual_private_fold_map_sha256':sha(RUNTIME/'actual-folds-private.json'),'manual_family_audit_sha256':sha(RUNTIME/'manual-family-audit-private.json'),
          'pre_packet_sha256':approved_sha,'code_sha256':source_hashes(),
          'results':results,'choices':choices,'refit_rows':{m:sum(r['model_id']==m for r in data) for m in choices},
          'refit_convergence_descriptive':{m:{'final_train_family_bce':a['curves'][-1]['train_family_bce'],
            'minimum_train_family_bce':min(c['train_family_bce'] for c in a['curves']),
            'loss_change_last20epochs':a['curves'][-1]['train_family_bce']-a['curves'][-20]['train_family_bce'],
            'epochs':len(a['curves'])} for m,a in artifacts.items()},
          'diagnostics_private_sha256':sha(RUNTIME/'diagnostics-private.json'),'heads_private_sha256':sha(RUNTIME/'full-heads-private.json'),
          'seconds':time.monotonic()-start,'export_verification':json.loads((RUNTIME/'export-verification.json').read_text()),
          'publication':'No upload, Git mutation or publication performed; STOP until independent POST review.'}
    write(RUNTIME/'post-packet.json',post);write(PUBLIC/'result.json',{**post,'post_packet_sha256':sha(RUNTIME/'post-packet.json')})
    print(json.dumps({'post_packet':str(RUNTIME/'post-packet.json'),'sha256':sha(RUNTIME/'post-packet.json')}))

def supervise(approved_sha):
    # Fresh review authorizes only the exact prepared packet, not changed code/data.
    packet=json.loads((RUNTIME/'pre-packet.json').read_text(encoding='utf-8'))
    if sha(RUNTIME/'pre-packet.json')!=approved_sha or packet['code_sha256']!=source_hashes():raise ValueError('PRE binding mismatch')
    if packet['plan']['allowed_training_model_ids']!=STUDY_MODELS:raise ValueError('Training scope differs from reviewed stage')
    if packet['plan']['allowed_oof_model_ids']!=OOF_MODELS:raise ValueError('OOF scope differs from reviewed stage')
    if (RUNTIME/'post-packet.json').exists():raise ValueError('Completed series exists; do not duplicate work')
    write(RUNTIME/'execution-stage.json',{'stage':'search'})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    process=subprocess.Popen([sys.executable,'-m','research.per_model_task_length_experiment','execute','--approved-pre-packet-sha',approved_sha],cwd=ROOT,env=env)
    start=time.monotonic()
    while process.poll() is None:
        elapsed=time.monotonic()-start
        try:stage=json.loads((RUNTIME/'execution-stage.json').read_text())['stage']
        except (OSError,ValueError):stage='search'
        if elapsed>=3600 or (stage=='search' and elapsed>=1800):
            process.kill();process.wait()
            write(PUBLIC/'result.json',{'experiment_id':'per-model-task-length-v1','status':'FAILED_HARD_TIMEOUT','seconds':elapsed,'stage':stage,'artifact_accepted':False})
            raise TimeoutError('Hard process limit; series stopped')
        time.sleep(.25)
    if process.returncode:
        write(PUBLIC/'result.json',{'experiment_id':'per-model-task-length-v1','status':'FAILED_PROCESS','exit_code':process.returncode,'artifact_accepted':False})
        raise RuntimeError('Series process failed; no continuation')

def export(artifacts,packet,deadline):
    if time.monotonic()>=deadline:raise TimeoutError('Overall budget')
    if set(artifacts)!=set(STUDY_MODELS):raise ValueError('Unified export must have four current official scalar heads')
    directory=RUNTIME/'bundle';directory.mkdir(exist_ok=True)
    retained=ROOT/'solutions/deepseek-phase-q'
    for name in DEEP_FILES:
        if sha(retained/name)!=packet['retained_deepseek_code_payload_sha256'][name]:raise ValueError('DeepSeek source changed')
        dest=directory/('retained_deepseek_solution.py' if name=='solution.py' else name)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(retained/name,dest)
    shutil.copyfile(ROOT/'research/per_model_task_length_features.py',directory/'length_features.py')
    # Serving function uses exactly the same pure NumPy arithmetic as research.
    import inspect
    from research.per_model_task_length_predictor import probability as infer
    code='import numpy as np\nfrom length_features import lengths, apply_scale\n'+inspect.getsource(infer)
    (directory/'length_inference.py').write_text(code,encoding='utf-8')
    write(directory/'length_heads.json',{model:{key:artifact[key] for key in ('config','mean','sd','parameters')} for model,artifact in artifacts.items()})
    solution="""import json\nfrom pathlib import Path\nfrom length_inference import probability\n_ROOT=Path(__file__).parent\n_HEADS=json.loads((_ROOT/'length_heads.json').read_text(encoding='utf-8'))\n_DEEPSEEK='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'\ndef are_robust(model_id, reasoning_effort, problems=None):\n    if problems is None: problems=reasoning_effort; reasoning_effort='default'\n    if not problems:return []\n    if model_id==_DEEPSEEK:\n        from retained_deepseek_solution import are_robust as retained\n        return retained(model_id,reasoning_effort,problems)\n    if model_id not in _HEADS:raise ValueError('Unknown official model_id')\n    return [bool(p>=.5) for p in probability(_HEADS[model_id],problems)]\n"""
    (directory/'solution.py').write_text(solution,encoding='utf-8')
    # Pure scalar head Torch vs NumPy numerical fixture; no LLM calls.
    from research.per_model_task_length_predictor import LengthMLP
    from research.per_model_task_length_features import lengths,apply_scale
    import torch
    errors={}
    for model,a in artifacts.items():
        net=LengthMLP(a['config']['hidden'])
        with torch.no_grad():
            for parameter,array in zip(net.parameters(),a['parameters']):parameter.copy_(torch.tensor(array))
            fixture=['x','a '*100,'б'*10000]
            x=torch.from_numpy(apply_scale(lengths(fixture),np.array(a['mean']),np.array(a['sd'])))
            expected=torch.sigmoid(net(x)).numpy()
        errors[model]=float(np.max(np.abs(expected-probability(a,fixture))))
        if errors[model]>1e-6:raise ValueError('Scalar inference parity')
    zips={}
    files=sorted(p for p in directory.rglob('*') if p.is_file())
    for small in (False,True):
        target=RUNTIME/('per-model-task-length-v1'+('-small' if small else '-main')+'.zip')
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
            for p in files:archive.write(p,str(p.relative_to(directory)).replace('\\','/'))
            if small:archive.writestr('small.txt','')
        zips['small' if small else 'main']={'path':str(target),'sha256':sha(target),'bytes':target.stat().st_size}
    # Import only exported modules from an unrelated clean folder; synthetic strings only.
    fixture_code="""import importlib.util, pathlib, sys\np=pathlib.Path(sys.argv[1]);sys.path.insert(0,str(p))\nspec=importlib.util.spec_from_file_location('exported_solution',p/'solution.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)\nfor model in ['Qwen/Qwen3.5-4B','Skywork/Skywork-OR1-Math-7B','allenai/Olmo-3-7B-Think','openai/gpt-oss-120b']:\n for effort in ['default','low','medium','high']:\n  a=m.are_robust(model,effort,['x','a '*100,'б'*10000]);b=m.are_robust(model,effort,['x','a '*100,'б'*10000]);assert a==b and len(a)==3 and all(type(x) is bool for x in a)\n assert m.are_robust(model,[])==[]\nassert m.are_robust('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','default',[])==[]\nprint('exported unified clean-folder interfaces/determinism passed')\n"""
    clean=RUNTIME/'clean-import-check';clean.mkdir(exist_ok=True)
    fixture=clean/'check.py';fixture.write_text(fixture_code,encoding='utf-8')
    env=dict(os.environ);env.pop('PYTHONPATH',None);env['CUDA_VISIBLE_DEVICES']=''
    check=subprocess.run([sys.executable,str(fixture),str(directory)],cwd=clean,env=env,capture_output=True,text=True,timeout=min(60,max(1,deadline-time.monotonic())))
    if check.returncode:raise ValueError('Clean import fixture failed: '+check.stderr[-1000:])
    expected_files={'solution.py','retained_deepseek_solution.py','phase_features.py','phase_predictor.py','artifacts/full-data.npz','artifacts/metadata.json','length_features.py','length_inference.py','length_heads.json'}
    if {str(p.relative_to(directory)).replace('\\','/') for p in files}!=expected_files:raise ValueError('ZIP privacy allowlist mismatch')
    write(RUNTIME/'export-verification.json',{'numpy_torch_scalar_max_abs_error':errors,'zips':zips,
          'retained_deepseek_byte_identity':True,'no_data_in_zip':True,'remote_or_backbone_execution_tested':False,
          'clean_folder_interfaces_determinism_passed':True,'covers_all_official_model_ids':True,'unified_submission_ready':False,
          'skywork':'fixed_fullfit_only_no_quality_claim','pending_checks':'Independent POST review; remote competition container/backbone execution unverified; upload restriction remains.'})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','execute'])
    parser.add_argument('--approved-pre-packet-sha')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif not args.approved_pre_packet_sha:parser.error('Fresh independent PRE review binding required')
    elif args.action=='run':supervise(args.approved_pre_packet_sha)
    else:run(args.approved_pre_packet_sha)

if __name__=='__main__':main()
