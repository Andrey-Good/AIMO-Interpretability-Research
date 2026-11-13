"""Qwen-only exploratory revision, frozen v1 folds, retained heads, Skywork coin."""
import argparse,inspect,json,os,shutil,subprocess,sys,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from research.qwen_task_length_v2_features import lengths,weights,scale_train,scale
from research.qwen_task_length_v2_predictor import fit_ensemble,probability,probability_member
from research.qwen_task_length_v2__support import QWEN,SKYWORK,KEPT,coin,metrics,intervals,sha,write

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'.runtime/per-model-task-length-v1'
RUNTIME=ROOT/'.runtime/qwen-task-length-v2'
PUBLIC=ROOT/'experiments/qwen-task-length-v2'
OLD_MAIN_SHA='6ad3e641910829aaa6e8948a06a06df58c06e3bb60930da908fcdb7c23aa9ca4'
SEARCH_SECONDS=600
TOTAL_SECONDS=1200
GRID=[dict(length='characters',hidden=h,lr=.03,weight_decay=wd,epochs=e,members=3)
      for h in (0,2,4) for wd in (.01,.1) for e in (100,500)]
GRID.append(dict(length='characters',hidden=2,lr=.01,weight_decay=.01,epochs=100,members=1))

def sources():
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted((ROOT/'research').glob('qwen_task_length_v2*.py'))}

def arrays(rows):
    return np.array([r['problem'] for r in rows],object),np.array([r['is_robust'] for r in rows],int),np.array([r['family_id'] for r in rows])

def check_fold(y,g,tr,va):
    if set(tr)&set(va) or set(g[tr])&set(g[va]):raise ValueError('Fold overlap')
    if len(set(y[tr]))!=2 or len(set(y[va]))!=2:raise ValueError('Class-incomplete fold')

def choose(scores):
    if len(scores)!=len(GRID):raise ValueError('Missing candidate score')
    def key(i):
        c=GRID[i];s=scores[i]
        if not np.isfinite(s['family_weighted_accuracy']) or not np.isfinite(s['family_weighted_logloss']):raise ValueError('Nonfinite score')
        params=(2 if c['hidden']==0 else 3*c['hidden']+1)*c['members']
        return (-s['family_weighted_accuracy'],s['family_weighted_logloss'],params,c['epochs'],-c['weight_decay'],c['lr'],i)
    return min(range(len(GRID)),key=key)

def v1_diagnosis(rows,frozen):
    d=json.loads((OLD/'diagnostics-private.json').read_text(encoding='utf-8'))
    private=[];folds=[];scale_checks=0
    for t in d['traces']:
        if not t['stage'].startswith(QWEN+':'):continue
        if t['stage'].endswith(':outerfit'):ids=frozen['outer'][t['fold']]['train']
        elif ':outer' in t['stage']:ids=frozen['outer'][int(t['stage'].split(':outer')[1])]['inner'][t['fold']]['train']
        else:ids=frozen['full_selection'][t['fold']]['train']
        p,y,g=arrays([rows[i] for i in ids]);mean,sd=scale_train(lengths(p),weights(g))
        if not np.array_equal(mean,np.array(t['artifact']['mean'])) or not np.array_equal(sd,np.array(t['artifact']['sd'])):raise ValueError('V1 scaler mismatch')
        scale_checks+=1
    for k,f in enumerate(frozen['outer']):
        tr=f['train'];va=f['validation'];saved=[r for r in d['oof'] if r['model_id']==QWEN and r['fold_id']==k]
        fit=next(t['artifact'] for t in d['traces'] if t['stage']==QWEN+':outerfit' and t['fold']==k)
        folds.append({'fold':k,'train_class_counts':np.bincount([int(rows[i]['is_robust']) for i in tr],minlength=2).tolist(),
          'test_class_counts':np.bincount([int(rows[i]['is_robust']) for i in va],minlength=2).tolist(),
          'correct':sum((r['probability']>=.5)==r['is_robust'] for r in saved),'predicted_true':sum(r['probability']>=.5 for r in saved),
          'train_bce_epoch1':fit['curves'][0]['train_family_bce'],'train_bce_last':fit['curves'][-1]['train_family_bce'],
          'train_accuracy_last':fit['curves'][-1]['train_family_accuracy'],'last20_bce_change':fit['curves'][-1]['train_family_bce']-fit['curves'][-20]['train_family_bce'],
          'config':fit['config']})
        private.extend({'fold':k,'provenance':r['provenance'],'label':r['is_robust'],'characters':len(r['problem']),
          'probability':r['probability'],'baseline_probability':r['majority_probability'],'correct':(r['probability']>=.5)==r['is_robust']} for r in saved)
    full=json.loads((OLD/'full-heads-private.json').read_text(encoding='utf-8'))[QWEN]
    exported=json.loads((OLD/'bundle/length_heads.json').read_text(encoding='utf-8'))[QWEN]
    if exported!={k:full[k] for k in ('config','mean','sd','parameters')}:raise ValueError('V1 export mismatch')
    oldgrid=[dict(length='characters',hidden=h,lr=lr,weight_decay=.01,epochs=e) for h in (2,4,8) for lr in (.01,.03) for e in (100,300)]
    scores=d['results'][QWEN]['final_selection_inner_scores']
    selected=min(range(12),key=lambda i:(-scores[i]['family_weighted_accuracy'],scores[i]['family_weighted_logloss'],oldgrid[i]['hidden'],oldgrid[i]['epochs'],oldgrid[i]['lr'],i))
    if oldgrid[selected]!=d['choices'][QWEN]:raise ValueError('V1 saved selection mismatch')
    summary={'folds':folds,'train_only_scalers_exact_checks':scale_checks,'native_bool_labels':all(type(r['is_robust']) is bool for r in rows),
      'refit_export_exact':True,'full_selection_reproduced_candidate':selected,'selected_score':scores[selected],
      'full_train_accuracy_last':full['curves'][-1]['train_family_accuracy'],
      'finding':'No demonstrated label/scaler/export/orientation/zero-init bug. Four false rows plus two true rows wrong. First two folds all-True; third train87.5% vs heldout25%, one short heldout task outside training lengths. Small-sample instability/overfit/extrapolation consistent, not proven sole cause.',
      'optimizer':'AdamW weight decay applies to all parameters including biases in v1 and v2, a declared method convention, not corrected as a bug.',
      'rescoring_limit':'Old outer-inner candidate probabilities not saved; full-selection choice independently reproduced from recorded final metrics; no new learned forward used.'}
    write(RUNTIME/'v1-diagnosis-private.json',{'summary':summary,'saved_outer_rows':private})
    return summary

def fixtures():
    x=np.array([[1.],[3.]]);w=np.array([.25,.75]);mean,sd=scale_train(x,w)
    assert np.array_equal(mean,[2.5]) and np.allclose(sd,np.sqrt(.75))
    assert np.allclose(np.sum(scale(x,mean,sd).ravel()*w),0,atol=1e-7)
    # Hand-authored arrays, no fitted parameters, optimization or real-task forward.
    a={'config':{'hidden':0},'mean':[0.],'sd':[1.],'parameters':[[[0.]],[0.]]}
    assert np.array_equal(probability_member(a,['x','abc']),[.5,.5])
    b={'config':{'hidden':2},'mean':[0.],'sd':[1.],'parameters':[[[0.],[0.]],[0.,0.],[[1.,1.]],[0.]]}
    assert np.array_equal(probability_member(b,['x','abc']),[.5,.5])
    assert np.array_equal(probability({'members':[a,b]},['x','abc']),[.5,.5])
    p=['x','α\n𝛑','a '*17,'same','same'];c=coin(SKYWORK,'default',p)
    assert all(type(v) is bool for v in c) and c==coin(SKYWORK,'default',p)
    assert c==list(reversed(coin(SKYWORK,'default',list(reversed(p)))))
    assert c==coin(SKYWORK,'default',p[:2])+coin(SKYWORK,'default',p[2:]) and c[-1]==c[-2]
    score=metrics(np.array([1,0]),np.array([.9,.1]),np.array(['a','b']));assert score['row_accuracy']==1
    scores=[{'family_weighted_accuracy':.5,'family_weighted_logloss':1.} for _ in GRID]
    assert choose(scores)==2 # linear ensemble,100epochs,stronger.1 decay on exact ties
    return {'hand_authored_math_fixtures':True,'coin_bool_unicode_repeat_batch_order':True,'selection_tie_fixture':True,'new_learned_fits':0,'learned_forward_calls':0}

def prepare():
    if (RUNTIME/'launch-receipt.json').exists():raise ValueError('Launch exists; preparation cannot overwrite running/history')
    data=json.loads((OLD/'prepared-private.json').read_text(encoding='utf-8'))
    rows=[r for r in data['rows'] if r['model_id']==QWEN]
    frozen=json.loads((OLD/'actual-folds-private.json').read_text(encoding='utf-8'))[QWEN]
    if len(rows)!=12 or any(type(r['is_robust']) is not bool for r in rows):raise ValueError('Exact unchanged 12 labelled Qwen rows required')
    p,y,g=arrays(rows);fold_counts=[]
    for k,f in enumerate(frozen['outer']):
        check_fold(y,g,np.array(f['train']),np.array(f['validation']))
        for s in f['inner']:check_fold(y,g,np.array(s['train']),np.array(s['validation']))
        fold_counts.append({'fold':k,'train':np.bincount(y[f['train']],minlength=2).tolist(),'validation':np.bincount(y[f['validation']],minlength=2).tolist()})
    for s in frozen['full_selection']:check_fold(y,g,np.array(s['train']),np.array(s['validation']))
    write(RUNTIME/'prepared-private.json',{'rows':rows})
    write(RUNTIME/'frozen-folds-private.json',frozen)
    oldzip=OLD/'per-model-task-length-v1-main.zip'
    if sha(oldzip)!=OLD_MAIN_SHA:raise ValueError('Accepted retained Main ZIP changed')
    with zipfile.ZipFile(oldzip) as z:
        retained_members={n:__import__('hashlib').sha256(z.read(n)).hexdigest() for n in z.namelist()}
    diagnosis=v1_diagnosis(rows,frozen);checks=fixtures();write(RUNTIME/'preparation-fixtures.json',checks)
    packet={'experiment_id':'qwen-task-length-v2','status':'PRE_READY_NO_FITS',
      'plan':{'goal':'Exploratory Qwen length-only revision after inspecting v1 outer results; user keeps Olmo/GPT/DeepSeek and explicitly replaces Skywork with label-blind coin.',
       'learned_model_ids':[QWEN],'retained_model_ids':list(KEPT),'coin_model_id':SKYWORK,
       'feature':'Exactly one scalar log1p(len(raw Unicode problem)); includes whitespace. No words/tokenizer/semantics/effort/labels as features.',
       'grid':GRID,'control_candidate':12,'control':'Exact v1 selected architecture/config with one component; seed42+CV fold, fullseed42. New inner refits allowed only after fresh PRE.',
       'seeds':'New candidates ensemble probability average of fixed seeds42+fold+[0,1,2]; control42+fold; fullrefit42+[0,1,2] or control42. No seed search.',
       'optimizer':'Full-batch AdamW, all parameters including bias decay, Tanh MLP or linear1→1 logits; no early stop/scheduler/dropout/class balancing. Family totalweight1; train-only mean/SD floor1e-6.',
       'splits':'Exact v1 corrected Qwen 3outer×2inner and 3 fullselection folds copied without relabel/regroup. All train/validation class complete. Existing outer exposure makes all new OOF exploratory.',
       'selection':'Maximum pooled INNER family-weighted accuracy at threshold.5; ties minimum logloss, fewer total ensemble parameters, shorterepochs, stronger decay, lowerLR, gridindex. No outer scores or v1 historical OOF used for selecting/config/routing. Full-data-CV choice frozen before new outer OOF is read; then all12-row refit that choice regardless outer score.',
       'retention':'Every inner component and ensemble probability, global row index, fold ID, label/group linkage, every per-epoch train and inner-validation BCE/ACC, gradientnorm, arrays/scaler saved privately. Validation curves diagnostic only; fixed candidate checkpoints100/500 only, no posthoc stop/seed/config choice. Outer-fit curves train-only.',
       'metrics':'Row and cluster-weighted accuracy/BA/logloss; train-majority baseline and conditional2000clusterbootstrap seed4242. Paired v1 OOF descriptive reference only. No multiplicity correction or independence/generalization claim.',
       'coin':'Skywork SHA256 domain aimo-skywork-coin-v2;seed=20261006 NUL; length-prefix8byte big-endian for each exact model_id, reasoning_effort, raw problem UTF8; firstdigestbyte bit0 -> bool. Fixed before outputs, label blind, no seed hunt. Pseudorandom marginal .5, not guaranteed50% on any finite batch. Text used only as coin key, not a learned or semantic feature.',
       'resource':{'cpu_threads':1,'gpu':False,'downloads':False,'search_hard_seconds':SEARCH_SECONDS,'series_hard_seconds':TOTAL_SECONDS,'max_search_component_fits':342,'max_full_refit_component_fits':3,'max_total_epochs':104100,'estimate':'v1 44400epochs/42.22methodseconds; new<=104100epochs with additional inner diagnostic forwards, plausibly a few CPU minutes, not measured. Deadline anchored once immediately before protected launch; no automatic retry.'},
       'export':'Main-only ZIP; exact accepted v1 payload bytes retained for Olmo/GPT/DeepSeek, original v1 length_heads.json retained unchanged (unused legacy Qwen/Sky records not routed). New Qwen ensemble artifact and Sky coin routed explicitly. No retained learned forward except PRE-authorized synthetic Qwen parity checks after refit; kept heads tested via dispatch stubs, DeepSeek noforward.',
       'gates':'STOP before fits until root fresh independent PRE approval; search→freeze→exploratoryOOF→fullrefit→export→actual POST; no publication until different fresh POST/root. No Git writes/upload.'},
      'v1_diagnostic_summary':diagnosis,'actual_fold_class_counts':fold_counts,
      'data_sha256':sha(RUNTIME/'prepared-private.json'),'fold_sha256':sha(RUNTIME/'frozen-folds-private.json'),
      'v1_data_sha256':sha(OLD/'prepared-private.json'),'v1_fold_sha256':sha(OLD/'actual-folds-private.json'),
      'v1_main_zip':{'path':str(oldzip),'sha256':OLD_MAIN_SHA,'members_sha256':retained_members},
      'v1_post_sha256':sha(OLD/'post-packet.json'),'v1_accepted_receipt_sha256':sha(ROOT/'experiments/per-model-task-length-v1/accepted-receipt.json'),
      'code_sha256':sources(),'fixture_receipt_sha256':sha(RUNTIME/'preparation-fixtures.json'),'diagnosis_private_sha256':sha(RUNTIME/'v1-diagnosis-private.json')}
    write(RUNTIME/'pre-packet.json',packet)
    for rel in packet['code_sha256']:
        target=RUNTIME/'source-snapshot'/Path(rel).name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,target)
    write(PUBLIC/'result.json',{'experiment_id':'qwen-task-length-v2','status':'PRE_READY_NO_FITS','rows':12,'split_groups':12,'classes':{'True':8,'False':4},'new_learned_fits':0,'code_sha256':packet['code_sha256'],'pre_packet_sha256':sha(RUNTIME/'pre-packet.json'),'commit_created':False})
    print(json.dumps({'packet':str(RUNTIME/'pre-packet.json'),'sha256':sha(RUNTIME/'pre-packet.json'),'new_learned_fits':0,'fixtures':checks}))

def validate(approved_sha):
    packet=json.loads((RUNTIME/'pre-packet.json').read_text(encoding='utf-8'))
    if sha(RUNTIME/'pre-packet.json')!=approved_sha or packet['code_sha256']!=sources():raise ValueError('Fresh PRE source binding mismatch')
    if sha(RUNTIME/'prepared-private.json')!=packet['data_sha256'] or sha(RUNTIME/'frozen-folds-private.json')!=packet['fold_sha256']:raise ValueError('Data/fold changed')
    if sha(Path(packet['v1_main_zip']['path']))!=OLD_MAIN_SHA:raise ValueError('Retained ZIP changed')
    return packet

def select(p,y,g,splits,stage,deadline,trace):
    scores=[]
    for ci,cfg in enumerate(GRID):
        pred=np.full(len(y),np.nan)
        for k,s in enumerate(splits):
            tr=np.array(s['train']);va=np.array(s['validation'])
            a=fit_ensemble(p[tr].tolist(),y[tr],g[tr],cfg,deadline,42+k,(p[va].tolist(),y[va],g[va]))
            component=[probability_member(m,p[va].tolist()).tolist() for m in a['members']]
            avg=np.mean(component,axis=0);pred[va]=avg
            trace.append({'stage':stage,'candidate':ci,'fold':k,'train_indices':tr.tolist(),'validation_indices':va.tolist(),
              'component_validation_probabilities':component,'ensemble_validation_probabilities':avg.tolist(),'artifact':a})
        included=np.isfinite(pred)
        if included.sum()!=sum(len(s['validation']) for s in splits):raise ValueError('Missing selection probabilities')
        scores.append(metrics(y[included],pred[included],g[included]))
    selected=choose(scores)
    return selected,scores

def execute(approved_sha):
    packet=validate(approved_sha)
    launch=json.loads((RUNTIME/'launch-receipt.json').read_text(encoding='utf-8'))
    if launch['child_pid']!=os.getpid() or launch['pre_packet_sha256']!=approved_sha or launch['anchor_utc']!=os.environ.get('AIMO_QWEN_V2_SUPERVISOR_ANCHOR'):raise ValueError('Protected supervisor launch required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('OMP_NUM_THREADS')!='1':raise ValueError('CPU-only launch required')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=launch['monotonic_anchor'];search=start+SEARCH_SECONDS;total=start+TOTAL_SECONDS
    rows=json.loads((RUNTIME/'prepared-private.json').read_text(encoding='utf-8'))['rows'];p,y,g=arrays(rows)
    frozen=json.loads((RUNTIME/'frozen-folds-private.json').read_text(encoding='utf-8'));trace=[]
    # Freeze final method before new outer outcomes are computed or read.
    selected,scores=select(p,y,g,frozen['full_selection'],'fullselection',search,trace)
    choice={'candidate':selected,'config':GRID[selected],'scores':scores,'frozen_before_new_outer_predictions':True}
    write(RUNTIME/'frozen-full-choice-private.json',choice)
    predicted=np.full(len(y),np.nan);baseline=np.full(len(y),np.nan);oof=[];outerchoices=[]
    for k,f in enumerate(frozen['outer']):
        tr=np.array(f['train']);va=np.array(f['validation'])
        ci,inner=select(p,y,g,f['inner'],'outer'+str(k),search,trace)
        a=fit_ensemble(p[tr].tolist(),y[tr],g[tr],GRID[ci],search,42+k)
        component=[probability_member(m,p[va].tolist()).tolist() for m in a['members']]
        predicted[va]=np.mean(component,axis=0);baseline[va]=np.average(y[tr],weights=weights(g[tr]))
        outerchoices.append({'fold':k,'candidate':ci,'scores':inner})
        trace.append({'stage':'outerfit','fold':k,'candidate':ci,'train_indices':tr.tolist(),'validation_indices':va.tolist(),'artifact':a,'component_validation_probabilities':component,'ensemble_validation_probabilities':predicted[va].tolist()})
        oof.extend({'row_index':int(i),'fold':k,'label':int(y[i]),'split_group':str(g[i]),'probability':float(predicted[i]),'baseline_probability':float(baseline[i])} for i in va)
        write(RUNTIME/'partial-diagnostics-private.json',{'traces':trace,'oof':oof,'outer_choices':outerchoices})
    if not np.isfinite(predicted).all():raise ValueError('Incomplete OOF')
    results={'oof':metrics(y,predicted,g),'baseline':metrics(y,baseline,g),'conditional_cluster_bootstrap':intervals(y,predicted,g),'scope':'exploratory reused v1 outer folds; final choice from full-data-CV only'}
    write(RUNTIME/'execution-stage.json',{'stage':'refit_export'})
    final=fit_ensemble(p.tolist(),y,g,choice['config'],total,42)
    write(RUNTIME/'full-qwen-head-private.json',final)
    write(RUNTIME/'diagnostics-private.json',{'traces':trace,'oof':oof,'outer_choices':outerchoices,'full_choice':choice,'results':results})
    verification=export(final,packet,total)
    count=sum(len(t['artifact']['members']) for t in trace)+len(final['members'])
    epochs=sum(len(m['curves']) for t in trace for m in t['artifact']['members'])+sum(len(m['curves']) for m in final['members'])
    post={'experiment_id':'qwen-task-length-v2','status':'POST_READY_UNREVIEWED','pre_packet_sha256':approved_sha,'code_sha256':sources(),
      'data_sha256':packet['data_sha256'],'fold_sha256':packet['fold_sha256'],'results':results,'final_choice':choice,
      'new_component_fit_count':count,'new_training_epochs':epochs,'diagnostics_private_sha256':sha(RUNTIME/'diagnostics-private.json'),
      'full_qwen_head_private_sha256':sha(RUNTIME/'full-qwen-head-private.json'),'frozen_full_choice_private_sha256':sha(RUNTIME/'frozen-full-choice-private.json'),
      'export_verification':verification,'seconds':time.monotonic()-start,'local_accepted':False,'remote_submitted':False,'commit_created':False,
      'limits':['Exploratory repeated outer folds after v1 inspected; no independent confirmation.','Tiny12 rows; conditional CI without initialization/tuning/multiplicity adjustment.','Fullrefit generalization unmeasured; no plateau claim.','Skywork coin marginal .5, not guaranteed batch balance; kept heads have no new performance estimate.','Remote container/backbone and upload untested.']}
    write(RUNTIME/'post-packet.json',post);write(PUBLIC/'result.json',{**post,'post_packet_sha256':sha(RUNTIME/'post-packet.json')})
    print(json.dumps({'post_packet':str(RUNTIME/'post-packet.json'),'sha256':sha(RUNTIME/'post-packet.json'),'fit_count':count}))

def export(final,packet,deadline):
    if time.monotonic()>=deadline:raise TimeoutError('Export budget')
    folder=RUNTIME/'bundle';folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(packet['v1_main_zip']['path']) as z:
        for name in z.namelist():
            if name=='solution.py':continue
            dest=folder/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
    shutil.copyfile(ROOT/'research/qwen_task_length_v2_features.py',folder/'qwen_features.py')
    infer='import numpy as np\nfrom qwen_features import lengths,scale\n'+inspect.getsource(probability_member)+'\n'+inspect.getsource(probability)
    (folder/'qwen_inference.py').write_text(infer,encoding='utf-8')
    (folder/'skywork_coin.py').write_text('import hashlib\n'+inspect.getsource(coin),encoding='utf-8')
    clean={'config':final['config'],'seeds':final['seeds'],'members':[{k:m[k] for k in ('config','seed','mean','sd','parameters')} for m in final['members']]}
    write(folder/'qwen_head.json',clean)
    solution="""import json
from pathlib import Path
from skywork_coin import coin
_ROOT=Path(__file__).parent
def are_robust(model_id,reasoning_effort,problems=None):
    if problems is None:problems=reasoning_effort;reasoning_effort='default'
    if not problems:return []
    if model_id=='Skywork/Skywork-OR1-Math-7B':return coin(model_id,reasoning_effort,problems)
    if model_id=='Qwen/Qwen3.5-4B':
        from qwen_inference import probability
        a=json.loads((_ROOT/'qwen_head.json').read_text(encoding='utf-8'))
        return [bool(p>=.5) for p in probability(a,problems)]
    if model_id in ('allenai/Olmo-3-7B-Think','openai/gpt-oss-120b'):
        from length_inference import probability
        a=json.loads((_ROOT/'length_heads.json').read_text(encoding='utf-8'))[model_id]
        return [bool(p>=.5) for p in probability(a,problems)]
    if model_id=='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B':
        from retained_deepseek_solution import are_robust as retained
        return retained(model_id,reasoning_effort,problems)
    raise ValueError('Unknown official model_id')
"""
    (folder/'solution.py').write_text(solution,encoding='utf-8')
    retained={n:sha(folder/n) for n in packet['v1_main_zip']['members_sha256'] if n!='solution.py'}
    if any(h!=packet['v1_main_zip']['members_sha256'][n] for n,h in retained.items()):raise ValueError('Retained bytes changed')
    expected=set(retained)|{'solution.py','qwen_features.py','qwen_inference.py','qwen_head.json','skywork_coin.py'}
    files={str(p.relative_to(folder)).replace('\\','/'):p for p in folder.rglob('*') if p.is_file()}
    if set(files)!=expected:raise ValueError('Bundle privacy allowlist mismatch')
    # Qwen synthetic parity only; retained model dispatch checked with stubs below.
    from research.qwen_task_length_v2_predictor import LengthNetwork
    import torch
    errors=[];fixture=['x','α'*100,'a '*1000]
    for member in final['members']:
        net=LengthNetwork(member['config']['hidden'])
        with torch.no_grad():
            for parameter,array in zip(net.parameters(),member['parameters']):parameter.copy_(torch.tensor(array))
            x=torch.from_numpy(scale(lengths(fixture),np.array(member['mean']),np.array(member['sd'])))
            expected_p=torch.sigmoid(net(x)).numpy()
        error=float(np.max(np.abs(expected_p-probability_member(member,fixture))))
        if error>1e-6:raise ValueError('Qwen synthetic export parity')
        errors.append(error)
    fixturecode="""import importlib.util,pathlib,sys,types
p=pathlib.Path(sys.argv[1]);sys.path.insert(0,str(p))
spec=importlib.util.spec_from_file_location('exported',p/'solution.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
q='Qwen/Qwen3.5-4B';sky='Skywork/Skywork-OR1-Math-7B';a=['x','α'*100,'a '*1000]
for model in (q,sky):
 for effort in ('default','low','medium','high'):
  result=s.are_robust(model,effort,a);assert result==s.are_robust(model,effort,a) and all(type(v) is bool for v in result)
  assert result==list(reversed(s.are_robust(model,effort,list(reversed(a)))))
  assert result==s.are_robust(model,effort,a[:1])+s.are_robust(model,effort,a[1:])
 assert s.are_robust(model,[])==[]
stub=types.ModuleType('length_inference');stub.probability=lambda artifact,problems:[.75]*len(problems);sys.modules['length_inference']=stub
for model in ('allenai/Olmo-3-7B-Think','openai/gpt-oss-120b'):assert s.are_robust(model,'high',a)==[True]*3
deep=types.ModuleType('retained_deepseek_solution');deep.are_robust=lambda model,effort,problems:[False]*len(problems);sys.modules['retained_deepseek_solution']=deep
assert s.are_robust('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','default',a)==[False]*3
print('Qwen/coin synthetic fixtures and retained dispatch stubs passed')
"""
    cleanfolder=RUNTIME/'clean-import-check';cleanfolder.mkdir(exist_ok=True);script=cleanfolder/'check.py';script.write_text(fixturecode,encoding='utf-8')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='');env.pop('PYTHONPATH',None)
    checked=subprocess.run([sys.executable,str(script),str(folder)],cwd=cleanfolder,env=env,capture_output=True,text=True,timeout=min(60,max(1,deadline-time.monotonic())))
    if checked.returncode:raise ValueError('Export interface failure: '+checked.stderr[-1000:])
    target=RUNTIME/'qwen-task-length-v2-main.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):z.write(p,name)
    verification={'main_zip':{'path':str(target),'sha256':sha(target),'bytes':target.stat().st_size},'retained_v1_members_byte_identical':retained,
      'qwen_component_numpy_torch_maxabs':errors,'synthetic_interfaces_and_retained_dispatch_stubs':True,'no_raw_data_labels_oof_in_zip':True,
      'skywork_coin_domain':'aimo-skywork-coin-v2;seed=20261006 NUL','skywork_quality_estimate':None,'remote_tested':False}
    write(RUNTIME/'export-verification.json',verification)
    return verification

def supervise(approved_sha):
    packet=validate(approved_sha)
    receipt_path=RUNTIME/'launch-receipt.json'
    if receipt_path.exists() or (RUNTIME/'post-packet.json').exists():raise ValueError('Attempt exists; no automatic retry')
    write(RUNTIME/'execution-stage.json',{'stage':'search'})
    anchor=datetime.now(timezone.utc).isoformat();start=time.monotonic()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',AIMO_QWEN_V2_SUPERVISOR_ANCHOR=anchor)
    with (RUNTIME/'stdout.txt').open('w',encoding='utf-8') as stdout,(RUNTIME/'stderr.txt').open('w',encoding='utf-8') as stderr:
        process=subprocess.Popen([sys.executable,'-m','research.qwen_task_length_v2_experiment','execute','--approved-pre-packet-sha',approved_sha],cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        receipt={'anchor_utc':anchor,'monotonic_anchor':start,'child_pid':process.pid,'executable':sys.executable,'pre_packet_sha256':approved_sha,'code_sha256':packet['code_sha256'],'cpu_threads':1,'cuda_visible_devices':'','search_hard_seconds':SEARCH_SECONDS,'total_hard_seconds':TOTAL_SECONDS,'status':'RUNNING'}
        write(receipt_path,receipt);print(json.dumps(receipt),flush=True)
        timeout=False
        while process.poll() is None:
            elapsed=time.monotonic()-start
            try:stage=json.loads((RUNTIME/'execution-stage.json').read_text(encoding='utf-8'))['stage']
            except (OSError,ValueError):stage='search'
            if elapsed>=TOTAL_SECONDS or (stage=='search' and elapsed>=SEARCH_SECONDS):process.kill();process.wait();timeout=True;break
            time.sleep(.25)
        receipt.update(status='FAILED_TIMEOUT' if timeout else ('COMPLETE' if process.returncode==0 else 'FAILED_PROCESS'),exit_code=process.returncode,wall_seconds=time.monotonic()-start)
        write(receipt_path,receipt)
    if timeout or process.returncode:
        write(PUBLIC/'failure-receipt.json',receipt);raise RuntimeError('Stopped attempt; preserve all files and request fresh review, no retry')
    print(json.dumps(receipt),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','execute']);parser.add_argument('--approved-pre-packet-sha')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif not args.approved_pre_packet_sha:parser.error('Fresh root PRE gate SHA required')
    elif args.action=='run':supervise(args.approved_pre_packet_sha)
    else:execute(args.approved_pre_packet_sha)

if __name__=='__main__':main()
