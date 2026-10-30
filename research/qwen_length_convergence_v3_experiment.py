"""Qwen-only longer trajectories; same data/folds, INNER ACC epoch selection."""
import argparse, ast, json, os, shutil, subprocess, sys, time, zipfile, inspect
from pathlib import Path
import numpy as np
from research.qwen_length_convergence_v3_features import lengths, weights, balanced_weights, scale_train, scale
from research.qwen_length_convergence_v3_predictor import fit_ensemble, probability, probability_member
from research.qwen_length_convergence_v3__support import (QWEN, metrics, intervals, sha, write, atomic_write,
    protected_identity, start_protected_child, verify_runtime_identity, choice_key, adequacy)

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'.runtime/balanced-per-model-length-v2-recovery-1'
RUNTIME=ROOT/'.runtime/qwen-length-convergence-v3'
PUBLIC=ROOT/'experiments/qwen-length-convergence-v3'
SEARCH_SECONDS=600
TOTAL_SECONDS=1200
MAX_EPOCHS=3000
CHECKPOINTS=(100,300,1000,3000)
MODES=[dict(length='characters',hidden=2,lr=.01,weight_decay=.01,members=1),
       dict(length='characters',hidden=4,lr=.03,weight_decay=.1,members=3)]
OLD_ZIP_SHA='c6634b7f2d978471431b0e9303cc0c2ff2be05e57fc8b4f1011b30c7eda406f4'

def sources():
    paths=sorted((ROOT/'research').glob('qwen_length_convergence_v3*.py'))
    paths += [ROOT/'research/balanced_per_model_length_v2_features.py',ROOT/'research/balanced_per_model_length_v2__support.py']
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths}

def arrays(rows):
    return np.array([r['problem'] for r in rows],object),np.array([r['is_robust'] for r in rows],int),np.array([r['family_id'] for r in rows])

def prepare():
    if (RUNTIME/'pre-packet.json').exists():raise ValueError('PRE exists: preserve frozen history')
    rows=[r for r in json.loads((OLD/'prepared-private.json').read_text(encoding='utf-8'))['rows'] if r['model_id']==QWEN]
    frozen=json.loads((OLD/'frozen-folds-private.json').read_text(encoding='utf-8'))[QWEN]
    p,y,g=arrays(rows)
    if len(rows)!=12 or np.bincount(y,minlength=2).tolist()!=[4,8] or len(set(g))!=12 or any(type(r['is_robust']) is not bool for r in rows):raise ValueError('Qwen scope changed')
    receipt=[]
    splits=[('full'+str(k),s) for k,s in enumerate(frozen['full_selection'])]
    for k,s in enumerate(frozen['outer']):
        splits.append(('outer'+str(k),s))
        splits += [('outer'+str(k)+'inner'+str(j),a) for j,a in enumerate(s['inner'])]
    for name,s in splits:
        tr=np.array(s['train']);va=np.array(s['validation'])
        if set(tr)&set(va) or set(g[tr])&set(g[va]) or len(set(y[tr]))!=2 or len(set(y[va]))!=2:raise ValueError('Fold/class guard')
        _,b=balanced_weights(y[tr],g[tr])
        receipt.append({'stage':name,'train_class_counts':np.bincount(y[tr],minlength=2).tolist(),'validation_class_counts':np.bincount(y[va],minlength=2).tolist(),'training_balance':b})
    # Arithmetic/nonlearning tests only: no network instantiated or fitted.
    bw,b=balanced_weights(np.array([0,1,1]),np.array(['a','b','c']))
    assert np.allclose(bw,[.5,.25,.25])
    mean,sd=scale_train(np.array([[1.],[3.]]),np.array([.25,.75]))
    assert np.allclose(mean,[2.5]) and np.allclose(sd,[np.sqrt(.75)])
    s={'family_weighted_accuracy':.75,'family_class_balanced_logloss':.8}
    assert choice_key(s,MODES[0],100,0)<choice_key(s,MODES[1],1,1)
    assert choice_key(s,MODES[0],99,0)<choice_key(s,MODES[0],100,0)
    # Verify the first100 math/initialization is unchanged without executing a learner.
    import torch
    from research import balanced_per_model_length_v2_predictor as previous
    from research import qwen_length_convergence_v3_predictor as current
    assert inspect.getsource(previous.LengthNetwork)==inspect.getsource(current.LengthNetwork)
    assert inspect.getsource(previous.probability_member)==inspect.getsource(current.probability_member)
    a=ast.parse(inspect.getsource(previous.fit_member)).body[0]
    b=ast.parse(inspect.getsource(current.fit_member)).body[0]
    stop=next(i for i,n in enumerate(a.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='curves' for t in n.targets))
    assert [ast.dump(n) for n in a.body[:stop]]==[ast.dump(n) for n in b.body[:stop]]
    oldloop=next(n for n in a.body if isinstance(n,ast.For));newloop=next(n for n in b.body if isinstance(n,ast.For))
    assert [ast.dump(n) for n in oldloop.body[1:-1]]==[ast.dump(n) for n in newloop.body[1:len(oldloop.body)-1]]
    # Hand-authored packed weights and moments: no network creation/forward/optimizer.
    roundtrip=RUNTIME/'packed-state-fixture.npz'
    np.savez_compressed(roundtrip,parameters=np.array([[1.,2.,3.],[4.,5.,6.]]),optimizer=np.array([[.1,.2,1],[.3,.4,2]]))
    restored=member_at({'trajectory':{'path':str(roundtrip)},'config':MODES[0],'seed':42,'mean':[0.],'sd':[1.],'parameter_shapes':[[1,2],[1]]},2)
    assert restored['parameters']==[[[4.,5.]],[6.]] and restored['optimizer_state_packed']==[.3,.4,2.]
    fixtures={'weight_scaler_ACC_tie_checks':True,'fold_class_group_guards':receipt,
              'v2_initialization_scaler_loss_optimizer_and_epoch_math_AST_identical':True,
              'nonlearning_packed_state_roundtrip':True,'fresh_learned_first100_equality_test_not_yet_run':True,
              'runtime':{'python':sys.version,'executable':sys.executable,'base_executable':sys._base_executable,'prefix':sys.prefix,'torch':torch.__version__,'numpy':np.__version__},
              'new_learned_fits':0,'learned_forward_calls':0}
    write(RUNTIME/'prepared-private.json',{'rows':rows});write(RUNTIME/'frozen-folds-private.json',frozen)
    write(RUNTIME/'preparation-fixtures.json',fixtures)
    oldzip=OLD/'balanced-per-model-length-v2-recovery-1-main.zip'
    if sha(oldzip)!=OLD_ZIP_SHA:raise ValueError('Accepted v2 ZIP changed')
    packet={'experiment_id':'qwen-length-convergence-v3','status':'PRE_READY_NO_FITS',
      'plan':{'goal':'User asks Qwen inversion diagnosis and sufficient epochs; fresh longer trajectories only for Qwen.',
       'learned_model_ids':[QWEN],'retained_models':'Olmo/GPT/DeepSeek/Skywork exact accepted v2 payload, no new fit/evaluation of their learned predictions.',
       'feature':'Same single log1p(raw Unicode character count including whitespace), train-only BASE family-weighted mean/SD floor1e-6, float32 coordinates.',
       'loss':'Same v2 training-only family-case weights b; a_c=sum(b)/(2sum_{train,label=c}b); BCE sum b_i*a_label*BCE_i; both classes required. Scaler uses base b, never class-adjusted weights. No LR class rescaling.',
       'optimizer':'Same v2 fullbatch AdamW all parameters including biases, fixed LR, Tanh. Fresh initialization with torch.manual_seed: no old optimizer states available, not literal continuation.',
       'modes':MODES,'max_epochs':MAX_EPOCHS,'diagnostic_checkpoints':CHECKPOINTS,
       'seeds':'mode0 one seed42+innerfold; mode1 seeds42+innerfold+[0,1,2]. Outerfit seeds42+outerfold+[0..members-1]; fullrefit42+[0..members-1]. No seed search.',
       'selection':'PRIMARY pooled INNER familyweighted ACC threshold .5; ties lower INNER family-class-balanced logloss, fewer total parameters, earlier common epoch, modeindex. BA secondary. For each mode one trajectory per innerfold/seed to3000, ensemble mean at every epoch1..3000 pooled across all inner validation rows; choose a single mode/common epoch, no per-fold epoch cherry-pick. Sameepoch weights explicitly restored from saved packed history for inspection. Fresh outer/full fits use selected exact epoch.',
       'changes_vs_v2':'Two method changes: longer epoch search AND primary criterion BA→ACC. Cannot attribute differences solely to more epochs. Known old outer results motivate this design; reused OOF exploratory, not confirmatory.',
       'folds':'Exact v2 Qwen12 rows/labels/groups, frozen3outer×2inner and full3fold. Full-data choice frozen before ANY new outer predictions. Outer epochs/mode only own inner. No old/new outer score or inversion used for selection/deployment.',
       'retention':'Per-epoch parameters and AdamW exp_avg/exp_avg_sq/step packed in one compressed artifact per component; parameter shapes define order. ALL component/ensemble inner probabilities and indices retained. Every epoch train+inner-val ACC/BA/ordinary+balancedBCE/gradient/LR; selected/best and final weights/states recoverable by epoch index. No 144000 tiny files.',
       'adequacy':'Report last up-to300 trainloss change, last up-to100 max gradient norm, best validation loss epoch and final-minus-best. Plot100/300/1000/3000 diagnostics and fullselection pooled curves. Maximum3000 or stable accuracy is not proof of plateau/convergence. Epoch selection is INNER early-best restoration, not early trajectory termination.',
       'metrics':'Row and familyweighted ACC/BA/logloss, balancedfamilylogloss, training-family majority baseline and descriptive old OOF inversion. Conditional2000 familybootstrap seed4242 with class-incomplete BA replicates counted. Does not capture tuning/init/multiple-comparison/reuse uncertainty.',
       'inversion':'Saved v1/v2 p→1-p arithmetic only; native labels unchanged; posthoc descriptive, never an eligible deployed candidate.',
       'resource':{'cpu_threads':1,'CUDA_VISIBLE_DEVICES':'','gpu':False,'downloads':False,'search_hard_seconds':600,'total_hard_seconds':1200,'max_long_inner_component_trajectories':36,'max_search_components':45,'max_refit_components':3,'max_total_components':48,'max_total_epochs':144000,'estimate':'Previous actual v2 122400epochs155.28s including451search+5refit; v3 fewer trajectories but packed state/probability retention each epoch. A few minutes plausible, not empirically measured; hard600/1200 protected process limits with NEW immutable anchor after fresh PRE/root. Old deadlines untouched. No auto retry.'},
       'export':'Retain all original v2 ZIP payload bytes, original solution renamed retained_v2_solution.py. New solution intercepts Qwen using qwen_heads.json only; others delegate retained implementation. Old Qwen payload may remain in preserved length_heads but unreachable by new dispatch. Main and Small add only new Qwen clean head, no raw data/curves/labels/IDs; Small adds empty small.txt. Synthetic Qwen parity and retained dispatch stub only; no learned other-model forward.',
       'runtime':'Reuse byte-anchored v2 repaired Windows launcher: actual interpreter, projectvenv, atomic receipt, nonce/PID/parent/anchor/packet/source identity, CPU1/CUDAempty, external watchdog. One attempt; failure terminal.',
       'gates':'NO FIT before fresh independent PRE/root gate. Fullchoice freeze→OOF→fullrefit→ZIP→neutral POST→different fresh review; no acceptance/upload/Git.'},
      'actual_coverage':{'rows':12,'groups':12,'class_counts':[4,8]},'code_sha256':sources(),
      'data_sha256':sha(RUNTIME/'prepared-private.json'),'fold_sha256':sha(RUNTIME/'frozen-folds-private.json'),
      'fixtures_sha256':sha(RUNTIME/'preparation-fixtures.json'),'inversion_private_sha256':sha(RUNTIME/'saved-qwen-inversion.json'),
      'original_sources':{str(OLD/p):sha(OLD/p) for p in ('prepared-private.json','frozen-folds-private.json','diagnostics-private.json')},
      'retained_zip':{'path':str(oldzip),'sha256':OLD_ZIP_SHA},'new_learned_fits':0,'learned_forward_calls':0}
    write(RUNTIME/'pre-packet.json',packet)
    for rel in sources():
        target=RUNTIME/'source-snapshot'/Path(rel).name;target.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/rel,target)
    write(PUBLIC/'result.json',{'experiment_id':'qwen-length-convergence-v3','status':'PRE_READY_NO_FITS','pre_packet_sha256':sha(RUNTIME/'pre-packet.json'),'coverage':packet['actual_coverage'],'new_learned_fits':0,'learned_forward_calls':0})
    print(json.dumps({'packet':str(RUNTIME/'pre-packet.json'),'sha256':sha(RUNTIME/'pre-packet.json'),'new_learned_fits':0}))

def validate(approved_sha):
    packet=json.loads((RUNTIME/'pre-packet.json').read_text(encoding='utf-8'))
    if sha(RUNTIME/'pre-packet.json')!=approved_sha or packet['code_sha256']!=sources():raise ValueError('PRE/source changed')
    for name,key in (('prepared-private.json','data_sha256'),('frozen-folds-private.json','fold_sha256')):
        if sha(RUNTIME/name)!=packet[key]:raise ValueError('Data/fold changed')
    if sha(Path(packet['retained_zip']['path']))!=packet['retained_zip']['sha256']:raise ValueError('Retained payload changed')
    return packet

def save_trajectory(member,name):
    folder=RUNTIME/'trajectories';folder.mkdir(exist_ok=True)
    path=folder/(name+'.npz');tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,parameters=member.pop('parameter_history'),optimizer=member.pop('optimizer_history'),
                        validation_probabilities=member.pop('validation_history'))
    os.replace(tmp,path)
    member['trajectory']={'path':str(path),'sha256':sha(path),'epochs':len(member['curves']),
                         'optimizer_layout':'parameter order; each parameter exp_avg(flat), exp_avg_sq(flat), scalarstep; model parameters same shape/order'}
    member['adequacy']=adequacy(member['curves'])
    return member

def member_at(member,epoch):
    with np.load(member['trajectory']['path']) as z:flat=z['parameters'][epoch-1];state=z['optimizer'][epoch-1].tolist()
    offset=0;parameters=[]
    for shape in member['parameter_shapes']:
        n=int(np.prod(shape));parameters.append(flat[offset:offset+n].reshape(shape).tolist());offset+=n
    return {**{k:member[k] for k in ('config','seed','mean','sd','parameter_shapes')},'restored_epoch':epoch,'parameters':parameters,'optimizer_state_packed':state}

def select(p,y,g,splits,stage,deadline,traces):
    included=sorted(i for s in splits for i in s['validation'])
    if len(set(included))!=len(included):raise ValueError('Repeated selection validation row')
    winner=None;curves=[];artifacts=[]
    for mi,mode in enumerate(MODES):
        pooled=np.full((MAX_EPOCHS,len(y)),np.nan);fold_artifacts=[]
        for k,s in enumerate(splits):
            tr=np.array(s['train']);va=np.array(s['validation']);cfg={**mode,'epochs':MAX_EPOCHS}
            a=fit_ensemble(p[tr].tolist(),y[tr],g[tr],cfg,deadline,42+k,(p[va].tolist(),y[va],g[va]))
            component=[m['validation_history'].copy() for m in a['members']]
            pooled[:,va]=np.mean(component,axis=0)
            for j,m in enumerate(a['members']):save_trajectory(m,f'{stage}-mode{mi}-fold{k}-seed{m["seed"]}')
            record={'stage':stage,'mode':mi,'fold':k,'train_indices':tr.tolist(),'validation_indices':va.tolist(),'artifact':a}
            traces.append(record);fold_artifacts.append(record)
            atomic_write(RUNTIME/'partial-traces-private.json',{'traces':traces})
        scores=[]
        for epoch in range(1,MAX_EPOCHS+1):
            s=metrics(y[included],pooled[epoch-1,included],g[included]);scores.append({'epoch':epoch,**s})
            key=choice_key(s,mode,epoch,mi)
            if winner is None or key<winner['key']:winner={'key':key,'mode':mi,'epoch':epoch,'score':s}
        path=RUNTIME/'trajectories'/f'{stage}-mode{mi}-pooled.npz'
        np.savez_compressed(path,ensemble_validation_probabilities=pooled[:,included],row_indices=included)
        curves.append({'mode':mi,'pooled_probabilities_path':str(path),'pooled_probabilities_sha256':sha(path),'epoch_scores':scores})
        artifacts.extend(fold_artifacts)
    selected={'mode':winner['mode'],'epochs':winner['epoch'],'config':{**MODES[winner['mode']],'epochs':winner['epoch']},'score':winner['score'],
              'criterion':'INNER familyweightedACC,balancedLL,parameters,earlierEpoch,modeindex','epoch_curves':curves}
    selected['restored_inner_members']=[{'fold':t['fold'],'members':[member_at(m,winner['epoch']) for m in t['artifact']['members']]} for t in artifacts if t['mode']==winner['mode']]
    write(RUNTIME/f'{stage}-selection-private.json',selected)
    return selected

def execute(approved_sha):
    packet=validate(approved_sha);launch=protected_identity(RUNTIME,approved_sha)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=launch['monotonic_anchor'];search=start+SEARCH_SECONDS;total=start+TOTAL_SECONDS
    rows=json.loads((RUNTIME/'prepared-private.json').read_text(encoding='utf-8'))['rows'];p,y,g=arrays(rows)
    frozen=json.loads((RUNTIME/'frozen-folds-private.json').read_text(encoding='utf-8'));traces=[];oof=[];outer=[]
    choice=select(p,y,g,frozen['full_selection'],'fullselection',search,traces)
    write(RUNTIME/'frozen-full-choice-private.json',{**choice,'frozen_before_new_outer_predictions':True})
    pred=np.full(len(y),np.nan);baseline=np.full(len(y),np.nan)
    for k,s in enumerate(frozen['outer']):
        c=select(p,y,g,s['inner'],f'outer{k}',search,traces);tr=np.array(s['train']);va=np.array(s['validation'])
        a=fit_ensemble(p[tr].tolist(),y[tr],g[tr],c['config'],search,42+k)
        for m in a['members']:save_trajectory(m,f'outerfit{k}-seed{m["seed"]}')
        pred[va]=probability(a,p[va].tolist());baseline[va]=np.average(y[tr],weights=weights(g[tr]))
        outer.append({'fold':k,'choice':c});traces.append({'stage':'outerfit','fold':k,'train_indices':tr.tolist(),'validation_indices':va.tolist(),'artifact':a})
        oof += [{'model_id':QWEN,'row_index':int(i),'fold':k,'label':int(y[i]),'split_group':str(g[i]),'probability':float(pred[i]),'baseline_probability':float(baseline[i])} for i in va]
    if not np.isfinite(pred).all():raise ValueError('Incomplete OOF')
    atomic_write(RUNTIME/'execution-stage.json',{'stage':'refit_export'})
    a=fit_ensemble(p.tolist(),y,g,choice['config'],total,42)
    for m in a['members']:save_trajectory(m,f'fullrefit-seed{m["seed"]}')
    write(RUNTIME/'full-head-private.json',a)
    results={'oof':metrics(y,pred,g),'majority':metrics(y,baseline,g),'conditional_family_CI':intervals(y,pred,g),'inversion_policy':'historical arithmetic only; no deployment inversion'}
    write(RUNTIME/'diagnostics-private.json',{'traces':traces,'oof':oof,'outer_choices':outer,'full_choice':choice,'results':results})
    verification=export(a,packet,total)
    fits=sum(len(t['artifact']['members']) for t in traces)+len(a['members'])
    epochs=sum(len(m['curves']) for t in traces for m in t['artifact']['members'])+sum(len(m['curves']) for m in a['members'])
    post={'experiment_id':'qwen-length-convergence-v3','status':'POST_READY_UNREVIEWED','pre_packet_sha256':approved_sha,'code_sha256':sources(),
          'results':results,'full_choice':{k:choice[k] for k in ('mode','epochs','config','score','criterion')},'new_component_fits':fits,'training_epochs':epochs,
          'data_sha256':packet['data_sha256'],'fold_sha256':packet['fold_sha256'],
          'diagnostics_private_sha256':sha(RUNTIME/'diagnostics-private.json'),'full_head_private_sha256':sha(RUNTIME/'full-head-private.json'),
          'frozen_full_choice_private_sha256':sha(RUNTIME/'frozen-full-choice-private.json'),'export_verification':verification,
          'seconds':time.monotonic()-start,'local_accepted':False,'remote_submitted':False,'commit_created':False,
          'limits':['Exploratory reused12rowOOF; two method changes longer epochs and BA→ACC selection.','3000cap/flat curves do not prove convergence.','Conditional CI omits tuning/reuse/initialization/multiplicity.','Fresh optimization, not resumed optimizer.','Historical inversion is posthoc descriptive; other heads no new quality estimate.']}
    write(RUNTIME/'post-packet.json',post);write(PUBLIC/'result.json',{**post,'post_packet_sha256':sha(RUNTIME/'post-packet.json')})
    print(json.dumps({'post_packet':str(RUNTIME/'post-packet.json'),'sha256':sha(RUNTIME/'post-packet.json')}))

def export(head,packet,deadline):
    if time.monotonic()>=deadline:raise TimeoutError('Export budget')
    folder=RUNTIME/'bundle';folder.mkdir(exist_ok=True)
    retained={}
    with zipfile.ZipFile(packet['retained_zip']['path']) as z:
        for name in z.namelist():
            if name.endswith('/') or name=='small.txt':continue
            destname='retained_v2_solution.py' if name=='solution.py' else name
            dest=folder/destname;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
            retained[name]={'export_name':destname,'sha256':sha(dest)}
    clean={'config':head['config'],'seeds':head['seeds'],'members':[{k:m[k] for k in ('config','seed','mean','sd','parameters')} for m in head['members']]}
    write(folder/'qwen_heads.json',clean)
    (folder/'solution.py').write_text("""import json
from pathlib import Path
_QWEN=json.loads((Path(__file__).parent/'qwen_heads.json').read_text(encoding='utf-8'))
def are_robust(model_id,reasoning_effort,problems=None):
    if problems is None:problems=reasoning_effort;reasoning_effort='default'
    if not problems:return []
    if model_id=='Qwen/Qwen3.5-4B':
        from length_inference import probability
        return [bool(p>=.5) for p in probability(_QWEN,problems)]
    from retained_v2_solution import are_robust as retained
    return retained(model_id,reasoning_effort,problems)
""",encoding='utf-8')
    # Retained scalar inference must be mathematically identical to new inference.
    old=json.loads((OLD/'pre-packet.json').read_text(encoding='utf-8'))
    if old['code_sha256']['research/balanced_per_model_length_v2_features.py']!=sha(ROOT/'research/balanced_per_model_length_v2_features.py'):raise ValueError('Feature dependency changed')
    import torch
    from research.qwen_length_convergence_v3_predictor import LengthNetwork
    fixture=['x','α'*100,'a '*1000];errors=[]
    for member in head['members']:
        net=LengthNetwork(member['config']['hidden'])
        with torch.no_grad():
            for parameter,array in zip(net.parameters(),member['parameters']):parameter.copy_(torch.tensor(array))
            x=torch.from_numpy(scale(lengths(fixture),np.array(member['mean']),np.array(member['sd'])))
            expected=torch.sigmoid(net(x)).numpy()
        error=float(np.max(np.abs(expected-probability_member(member,fixture))))
        if error>1e-6:raise ValueError('Qwen synthetic parity failed')
        errors.append(error)
    code="""import sys,pathlib,types
p=pathlib.Path(sys.argv[1]);sys.path.insert(0,str(p))
import solution
fixture=['x','α'*100,'a '*1000]
model='Qwen/Qwen3.5-4B'
for effort in ('default','low','medium','high'):
 r=solution.are_robust(model,effort,fixture);assert len(r)==3 and all(type(v) is bool for v in r)
 assert r==solution.are_robust(model,effort,fixture)
 assert r==list(reversed(solution.are_robust(model,effort,list(reversed(fixture)))))
 assert r==solution.are_robust(model,effort,fixture[:1])+solution.are_robust(model,effort,fixture[1:])
assert solution.are_robust(model,[])==[]
assert solution.are_robust(model,fixture)==solution.are_robust(model,'default',fixture)
stub=types.ModuleType('retained_v2_solution');stub.are_robust=lambda m,e,p:[False]*len(p);sys.modules['retained_v2_solution']=stub
for m in ('allenai/Olmo-3-7B-Think','openai/gpt-oss-120b','deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','Skywork/Skywork-OR1-Math-7B'):
 assert solution.are_robust(m,'high',fixture)==[False]*3
print('Qwen parity/interface; retained other-model dispatch stub passed')
"""
    check=RUNTIME/'clean-import-check';check.mkdir(exist_ok=True);script=check/'check.py';script.write_text(code,encoding='utf-8')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONPATH',None)
    checked=subprocess.run([sys.executable,'-B',str(script),str(folder)],cwd=check,env=env,capture_output=True,text=True,timeout=min(60,max(1,deadline-time.monotonic())))
    if checked.returncode:raise ValueError('Export interface: '+checked.stderr[-1000:])
    files={str(p.relative_to(folder)).replace('\\','/'):p for p in folder.rglob('*') if p.is_file()}
    allowed={r['export_name'] for r in retained.values()}|{'solution.py','qwen_heads.json'}
    if set(files)!=allowed:raise ValueError('Privacy allowlist mismatch')
    zipreceipts={}
    for kind in ('main','small'):
        path=RUNTIME/f'qwen-length-convergence-v3-{kind}.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for name,p in sorted(files.items()):z.write(p,name)
            if kind=='small':z.writestr('small.txt','')
        zipreceipts[kind]={'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
    receipt={'zips':zipreceipts,'all_original_v2_payload_bytes_preserved':retained,'new_Qwen_numpy_torch_maxabs':errors,
             'Qwen_synthetic_interfaces':True,'other_model_dispatch_stub_only':True,'other_model_learned_forward_calls':0,'privacy_allowlist':sorted(allowed),'remote_tested':False}
    write(RUNTIME/'export-verification.json',receipt)
    return receipt

def supervise(approved_sha):
    packet=validate(approved_sha)
    receipt_path=RUNTIME/'launch-receipt.json'
    if receipt_path.exists() or (RUNTIME/'post-packet.json').exists():raise ValueError('Attempt exists; no automatic retry')
    atomic_write(RUNTIME/'execution-stage.json',{'stage':'search'})
    with (RUNTIME/'stdout.txt').open('w',encoding='utf-8') as stdout,(RUNTIME/'stderr.txt').open('w',encoding='utf-8') as stderr:
        process,receipt=start_protected_child(RUNTIME,approved_sha,['-m','research.qwen_length_convergence_v3_experiment','execute','--approved-pre-packet-sha',approved_sha],packet['code_sha256'],SEARCH_SECONDS,TOTAL_SECONDS,stdout,stderr)
        start=receipt['monotonic_anchor'];print(json.dumps({k:v for k,v in receipt.items() if k!='launch_nonce'}),flush=True)
        timeout=False
        while process.poll() is None:
            elapsed=time.monotonic()-start
            try:stage=json.loads((RUNTIME/'execution-stage.json').read_text(encoding='utf-8'))['stage']
            except (OSError,ValueError):stage='search'
            if elapsed>=TOTAL_SECONDS or (stage=='search' and elapsed>=SEARCH_SECONDS):process.kill();process.wait();timeout=True;break
            time.sleep(.25)
        identity_ok=False
        if process.returncode==0 and not timeout:
            try:
                verify_runtime_identity(RUNTIME,receipt)
                if not (RUNTIME/'post-packet.json').exists():raise ValueError('Process exited without POST')
                identity_ok=True
            except (OSError,ValueError):pass
        receipt.update(status='FAILED_TIMEOUT' if timeout else ('COMPLETE' if identity_ok else 'FAILED_PROCESS_OR_IDENTITY'),exit_code=process.returncode,wall_seconds=time.monotonic()-start)
        atomic_write(receipt_path,receipt)
    if not identity_ok:
        write(PUBLIC/'failure-receipt.json',{k:v for k,v in receipt.items() if k!='launch_nonce'});raise RuntimeError('Stopped attempt; preserve files, fresh review required, no retry')
    print(json.dumps({k:v for k,v in receipt.items() if k!='launch_nonce'}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','execute']);parser.add_argument('--approved-pre-packet-sha')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif not args.approved_pre_packet_sha:parser.error('Fresh root PRE SHA required')
    elif args.action=='run':supervise(args.approved_pre_packet_sha)
    else:execute(args.approved_pre_packet_sha)

if __name__=='__main__':main()
