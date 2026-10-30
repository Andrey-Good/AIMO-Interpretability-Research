"""Three class-balanced scalar heads, frozen v1 folds, retained DeepSeek, Sky coin."""
import argparse,csv,inspect,json,os,shutil,subprocess,sys,time,zipfile
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from research.balanced_per_model_length_v2_features import lengths,weights,balanced_weights,scale_train,scale
from research.balanced_per_model_length_v2_predictor import fit_ensemble,probability,probability_member
from research.balanced_per_model_length_v2__support import QWEN,SKYWORK,OLMO,GPT,DEEPSEEK,STUDY,coin,metrics,intervals,sha,write,atomic_write,protected_identity,start_protected_child,verify_runtime_identity

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'.runtime/per-model-task-length-v1'
RUNTIME=ROOT/'.runtime/balanced-per-model-length-v2-recovery-1'
PUBLIC=ROOT/'experiments/balanced-per-model-length-v2-recovery-1'
OLD_MAIN_SHA='6ad3e641910829aaa6e8948a06a06df58c06e3bb60930da908fcdb7c23aa9ca4'
SEARCH_SECONDS=570
TOTAL_SECONDS=1170
GRID=[dict(length='characters',hidden=h,lr=.03,weight_decay=wd,epochs=e,members=3)
      for h in (0,2,4) for wd in (.01,.1) for e in (100,500)]
GRID.append(dict(length='characters',hidden=2,lr=.01,weight_decay=.01,epochs=100,members=1))
GPT_GRID=[dict(length='characters',hidden=h,lr=lr,weight_decay=.01,epochs=e,members=1)
          for h in (2,4,8) for lr in (.01,.03) for e in (100,300)]
FIXED=dict(length='characters',hidden=2,lr=.01,weight_decay=.01,epochs=100,members=1)
DEEP_FILES=('retained_deepseek_solution.py','phase_features.py','phase_predictor.py','artifacts/full-data.npz','artifacts/metadata.json')

def sources():
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted((ROOT/'research').glob('balanced_per_model_length_v2*.py'))}

def arrays(rows):
    return np.array([r['problem'] for r in rows],object),np.array([r['is_robust'] for r in rows],int),np.array([r['family_id'] for r in rows])

def check_fold(y,g,tr,va):
    if set(tr)&set(va) or set(g[tr])&set(g[va]):raise ValueError('Fold overlap')
    if len(set(y[tr]))!=2 or len(set(y[va]))!=2:raise ValueError('Class-incomplete fold')

def choose(scores,grid):
    if len(scores)!=len(grid):raise ValueError('Missing candidate score')
    def key(i):
        c=grid[i];s=scores[i]
        if s['family_weighted_balanced_accuracy'] is None or not np.isfinite(s['family_weighted_balanced_accuracy']) or not np.isfinite(s['family_class_balanced_logloss']):raise ValueError('Nonfinite/class-incomplete score')
        params=(2 if c['hidden']==0 else 3*c['hidden']+1)*c['members']
        return (-s['family_weighted_balanced_accuracy'],s['family_class_balanced_logloss'],params,c['epochs'],-c['weight_decay'],c['lr'],i)
    return min(range(len(grid)),key=key)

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
    scores=[{'family_weighted_balanced_accuracy':.5,'family_class_balanced_logloss':1.} for _ in GRID]
    assert choose(scores,GRID)==2 # linear ensemble,100epochs,stronger.1 decay on exact ties
    bw,info=balanced_weights(np.array([0,1,1]),np.array(['a','b','c']))
    assert np.allclose(bw,[.5,.25,.25]) and np.allclose(info['class_factors'],[1.5,.75])
    mixed,_=balanced_weights(np.array([0,1,1]),np.array(['a','a','b']))
    assert np.allclose(mixed,[.5,1/6,1/3])
    try:balanced_weights(np.array([1,1]),np.array(['a','b']))
    except ValueError:pass
    else:raise AssertionError('Missing-class guard failed')
    return {'hand_authored_math_fixtures':True,'train_class_mass_half_mixed_family_fixture':True,'missing_class_guard':True,'coin_bool_unicode_repeat_batch_order':True,'selection_BA_tie_fixture':True,'new_learned_fits':0,'learned_forward_calls':0}

def deepseek_balance_check():
    folder=ROOT/'.runtime/phase-q-submission-v1'
    preparation=json.loads((folder/'preparation-receipt.json').read_text(encoding='utf-8'))
    fit=json.loads((folder/'fit/receipt.json').read_text(encoding='utf-8'))
    ready=ROOT/'data/eos-corpus/ready.csv'
    if sha(ready)!=preparation['ready_csv_sha256']:raise ValueError('DeepSeek accepted ready rows changed')
    rows=list(csv.DictReader(ready.open(encoding='utf-8-sig',newline='')))
    if fit['status']!='completed' or set(fit['train_case_ids'])!={r['case_id'] for r in rows}:raise ValueError('DeepSeek fit-row binding mismatch')
    sizes=Counter(r['family_id'] for r in rows);flabel={}
    for r in rows:
        if r['historical_robust'] not in ('True','False'):raise ValueError('Bad DeepSeek label')
        c=int(r['historical_robust']=='True')
        if r['family_id'] in flabel and flabel[r['family_id']]!=c:raise ValueError('Mixed DeepSeek family label')
        flabel[r['family_id']]=c
    mass=[sum(1/sizes[r['family_id']] for r in rows if int(r['historical_robust']=='True')==c) for c in (0,1)]
    factors=[sum(mass)/(2*v) for v in mass]
    if len(rows)!=428 or len(sizes)!=72 or mass!=[36.,36.] or factors!=[1.,1.]:raise ValueError('Retained DeepSeek objective is not already balanced')
    actual=np.array([len(rows)/(len(sizes)*sizes[r['family_id']]) for r in rows],np.float32)
    y=np.array([int(r['historical_robust']=='True') for r in rows])
    source=Path('C:/Dev/AIMO-phase-summary-study/research/phase_summary_predictor.py')
    receipt={'cases':428,'families':72,'row_class_counts':dict(Counter(r['historical_robust'] for r in rows)),
      'family_class_counts':dict(Counter(str(c) for c in flabel.values())),'base_family_class_mass':mass,'extra_class_factors':factors,
      'actual_float32_mean1_coefficient_class_sums':[float(actual[y==c].sum(dtype=np.float64)) for c in (0,1)],
      'objective':'Actual historical weights_i=N/(F*n_family), weighted case BCE; each family equal total coefficient,36families perclass. Extra classfactor1; minibatches need not have equal labels. Float32 rounding does not change the mathematical objective.',
      'ready_csv_sha256':sha(ready),'fit_receipt_sha256':sha(folder/'fit/receipt.json'),'preparation_receipt_sha256':sha(folder/'preparation-receipt.json'),
      'weight_source_path':str(source),'weight_source_sha256':sha(source),'weight_source_lines':'24-26;164-167',
      'retained_decision':'Keep accepted phase_Q full428 bytes; no new DeepSeek fit/forward, H5/backbone not read.'}
    write(RUNTIME/'deepseek-balance-check.json',receipt)
    return receipt

def prepare():
    if (RUNTIME/'launch-receipt.json').exists():raise ValueError('Launch exists; cannot overwrite history')
    data=json.loads((OLD/'prepared-private.json').read_text(encoding='utf-8'))
    rows=[r for r in data['rows'] if r['model_id'] in STUDY]
    oldfolds=json.loads((OLD/'actual-folds-private.json').read_text(encoding='utf-8'))
    frozen={m:oldfolds[m] for m in STUDY};counts={};balance=[]
    for model in STUDY:
        sub=[r for r in rows if r['model_id']==model];p,y,g=arrays(sub)
        if len(sub)!={QWEN:12,OLMO:9,GPT:37}[model] or any(type(r['is_robust']) is not bool for r in sub):raise ValueError('Model label scope changed')
        counts[model]={'rows':len(y),'groups':len(set(g)),'class_counts':np.bincount(y,minlength=2).tolist(),'outer':[]}
        splits=[]
        for k,f in enumerate(frozen[model]['outer']):
            check_fold(y,g,np.array(f['train']),np.array(f['validation']));splits.append(('outer'+str(k),f))
            for j,inner in enumerate(f.get('inner',[])):
                check_fold(y,g,np.array(inner['train']),np.array(inner['validation']));splits.append(('inner'+str(k)+':'+str(j),inner))
            counts[model]['outer'].append({'fold':k,'train':np.bincount(y[f['train']],minlength=2).tolist(),'validation':np.bincount(y[f['validation']],minlength=2).tolist()})
        for j,f in enumerate(frozen[model].get('full_selection',[])):
            check_fold(y,g,np.array(f['train']),np.array(f['validation']));splits.append(('fullselection'+str(j),f))
        for stage,f in splits:
            tr=np.array(f['train']);_,b=balanced_weights(y[tr],g[tr]);balance.append({'model_id':model,'stage':stage,'train_indices':tr.tolist(),'train_class_weights':b})
        _,b=balanced_weights(y,g);balance.append({'model_id':model,'stage':'fullrefit','train_class_weights':b})
    write(RUNTIME/'prepared-private.json',{'rows':rows});write(RUNTIME/'frozen-folds-private.json',frozen)
    write(RUNTIME/'training-balance-private.json',balance)
    oldzip=OLD/'per-model-task-length-v1-main.zip'
    if sha(oldzip)!=OLD_MAIN_SHA:raise ValueError('Accepted retained ZIP changed')
    with zipfile.ZipFile(oldzip) as z:
        retained={n:__import__('hashlib').sha256(z.read(n)).hexdigest() for n in DEEP_FILES}
    diagnosis=v1_diagnosis([r for r in rows if r['model_id']==QWEN],frozen[QWEN])
    deep=deepseek_balance_check();checks=fixtures();write(RUNTIME/'preparation-fixtures.json',checks)
    packet={'experiment_id':'balanced-per-model-length-v2-recovery-1','status':'PRE_READY_NO_FITS',
      'plan':{'goal':'User requests class balancing for all trained scalar networks; retrain Qwen/Olmo/GPT, retain already class-balanced phase_Q DeepSeek, Skywork fixed coin.',
       'learned_model_ids':list(STUDY),'retained_model_ids':[DEEPSEEK],'coin_model_id':SKYWORK,
       'feature':'One scalar log1p(raw Unicode character count), including whitespace; no word/token/semantic/effort/label feature.',
       'qwen_grid':GRID,'qwen_control_candidate':12,'qwen_control':'Same selectedv1 architecture/LR/decay/epochs/single-seed policy, but NOW class-balanced loss; not the old unbalanced method. Historical v1 OOF only descriptive reference.',
       'gpt_grid':GPT_GRID,'olmo_fixed':FIXED,
       'seeds':'Qwen12ensemble candidates seeds42+fold+[0,1,2]; balancedcontrol/GPT/Olmo one seed42+fold. Fullrefit seed42+[0,1,2] or42. No seed search.',
       'loss':'Training-only: b_i=(1/n_family)/sum_j(1/n_family_j), W_c=sum_{train,label=c}b_i, W=sum_train b_i=1, a_c=W/(2W_c); u_i=b_i*a_label. BCE=sum u_i*BCE_i, eachclass lossweight.5. Fail missingclass. Base family totalweight1 before balancing; afterclassfactors family totalweight need not stayequal, especially GPTmixed labels. These weights balance objective mass, not equal per-example realized gradientnorm. No class-specific/global LR change.',
       'transform':'Train-only weighted mean/SD using BASE equal-family b_i, not class-adjusted u_i; SDfloor1e-6, float32 coordinates. Labels excluded from scaler.',
       'optimizer':'FullbatchAdamW with decay on ALL parameters including biases, no silent bugfix; Tanh MLP/linear logits; fixed LR/epochs, no earlystop/dropout/scheduler.',
       'splits':'Exact acceptedv1 corrected per-model folds/labels/texts: Qwen3outer×2inner, GPT3outer×2inner, Olmo2fold descriptive OOF. All relevant classes complete. Knownv1outer results motivate newdesign; repeatedOOF exploratory, not clean independenttest.',
       'selection':'Maximize pooled INNER family-weighted BALANCED ACCURACY threshold.5. Exact ties: smallest INNER family-class-balanced logloss, fewer ensembleparams, shorter epochs,strongerdecay,lowerLR,gridindex. Validation own class masses used only for metric BA/balancedlogloss, NEVER trainingweights/scaler. All full-data-CV choices frozen before computing newouter outcomes; allrowrefit uses those choices regardless outermetric.',
       'retention':'ALL inner component/ensemble probabilities/globalrowindices/foldIDs/label+group links, all epochtrain balancedBCE/ordinaryfamilyBCE/ACC/BA, inner-valordinary+balancedBCE/ACC/BA, gradientnorm, arrays/scalers/classfactor receipts retained privately. Only fixed candidate100/500(Qwen),100/300(GPT) checkpoints selected; curves diagnostic, no posthoc checkpoint/seedpick. Outerfit curves trainonly.',
       'metrics':'Report row and familyweightedACC/BA/logloss AND family-class-balancedlogloss; baseline training-family-majority probabilities and .5coin expectedACC. Family-weighted primaryBA matches balancing goal; rowACC may decrease. Conditional2000familybootstrap seed4242, skip/count oneclassBA replicates; no selection/init/source/multiplicity correction.',
       'olmo':'Fixed hidden2 LR.01 decay.01 epochs100 onecomponent,2fold descriptiveOOF noarchitecturetuning.',
       'deepseek':'Actual428cases213True215False;72families36/36 with equal-familycaseBCE alreadyequalclassmass36/36. Additionalfactors1, so retainbyteexact without newfit/GPU/forward.',
       'coin':'Skywork fixed SHA256 domain aimo-skywork-coin-v2;seed=20261006 NUL;8bytebigendian lengthprefix exactmodelid/effort/rawproblemUTF8; digestbyte0bit0bool. No labelread/seedhunt; pseudorandom marginal.5 not guaranteedfinitebatchbalance. Text only label-blind coin key, not a learnedsemanticfeature.',
       'resource':{'cpu_threads':1,'gpu':False,'downloads':False,'search_hard_seconds':SEARCH_SECONDS,'series_hard_seconds':TOTAL_SECONDS,'max_search_component_fits':455,'max_full_refit_component_fits':5,'max_total_component_fits':460,'max_total_epochs':127200,'estimate':'v1 44400epochs/42.22methodseconds; new127200max plusinnerdiagnosticforwards plausibly fewminutes, not measured. Failed original attempt used3.0196s and remains terminal/unchanged. New explicit recovery attempt proposes570/1170s, reserving30s from original600/1200 for failedstart and nonlearning recovery tests, no silentreset/extension. Fresh anchor only after newPRE/rootgate; noautomaticretry.'},
       'export':'Main and Small ZIP with identical3newbalanced lengthheads+Skycoin+5exactretainedDeepseekmembers; Small adds onlyempty small.txt. No oldQwen/Olmo/GPT/Skyweights routed or included; no rawdata/labels/OOF/IDs. Afterrefit syntheticnewheadparity only; DeepSeekdispatchstub, no retainedforward. No upload.',
       'launcher_recovery':'Actual Windows Python interpreter is resolved from sys._base_executable, not PATH. __PYVENV_LAUNCHER__ preserves projectvenv. Atomic STARTINGreceipt precedes child, then RUNNING actualPID. Child awaits bounded5s, checks actualPID,parent,venv,interpreter,randomnonce,anchor,packetSHA,CPUenv and writes identityreceipt before fit. No fit during technical tests; failedsource/packet/attempt archived byteexact.',
       'gates':'STOP before anylearnedfits/forward until freshrootPREgate; fullchoicesfreeze→OOF→allrowrefit→export→actualPOST→differentfreshreview. NoGit/upload/browser/modeldownload.'},
      'v1_qwen_diagnostic_summary':diagnosis,'deepseek_balance_check':deep,'actual_coverage_and_fold_classes':counts,
      'data_sha256':sha(RUNTIME/'prepared-private.json'),'fold_sha256':sha(RUNTIME/'frozen-folds-private.json'),'training_balance_private_sha256':sha(RUNTIME/'training-balance-private.json'),
      'v1_data_sha256':sha(OLD/'prepared-private.json'),'v1_fold_sha256':sha(OLD/'actual-folds-private.json'),
      'v1_main_zip':{'path':str(oldzip),'sha256':OLD_MAIN_SHA,'members_sha256':retained},
      'v1_post_sha256':sha(OLD/'post-packet.json'),'v1_accepted_receipt_sha256':sha(ROOT/'experiments/per-model-task-length-v1/accepted-receipt.json'),
      'archived_no_fit_previous_pre_sha256':'aa98620c1a714e817f01115e85b363a30dbeaac69dc42803c93e70e0340b0cd5',
      'failed_attempt_archive':str(ROOT/'.runtime/balanced-length-failed-attempts/20261006T125943-pre1a3b69c1'),
      'failed_attempt_pre_sha256':'1a3b69c14d9089bd1faa4bb61aa545b459bb0632590a03a4d56f0049ec2cd3b8',
      'technical_recovery_receipt_sha256':sha(RUNTIME/'technical-recovery-receipt.json'),
      'code_sha256':sources(),'fixture_receipt_sha256':sha(RUNTIME/'preparation-fixtures.json'),'diagnosis_private_sha256':sha(RUNTIME/'v1-diagnosis-private.json')}
    write(RUNTIME/'pre-packet.json',packet)
    for rel in packet['code_sha256']:
        target=RUNTIME/'source-snapshot'/Path(rel).name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,target)
    write(PUBLIC/'result.json',{'experiment_id':'balanced-per-model-length-v2-recovery-1','status':'PRE_READY_NO_FITS','coverage':counts,'new_learned_fits':0,'code_sha256':packet['code_sha256'],'pre_packet_sha256':sha(RUNTIME/'pre-packet.json'),'commit_created':False})
    print(json.dumps({'packet':str(RUNTIME/'pre-packet.json'),'sha256':sha(RUNTIME/'pre-packet.json'),'new_learned_fits':0,'fixtures':checks}))

def validate(approved_sha):
    packet=json.loads((RUNTIME/'pre-packet.json').read_text(encoding='utf-8'))
    if sha(RUNTIME/'pre-packet.json')!=approved_sha or packet['code_sha256']!=sources():raise ValueError('Fresh PRE source binding mismatch')
    if sha(RUNTIME/'prepared-private.json')!=packet['data_sha256'] or sha(RUNTIME/'frozen-folds-private.json')!=packet['fold_sha256']:raise ValueError('Data/fold changed')
    if sha(Path(packet['v1_main_zip']['path']))!=OLD_MAIN_SHA:raise ValueError('Retained ZIP changed')
    return packet

def select(p,y,g,splits,stage,deadline,trace,grid,model):
    scores=[]
    for ci,cfg in enumerate(grid):
        pred=np.full(len(y),np.nan)
        for k,s in enumerate(splits):
            tr=np.array(s['train']);va=np.array(s['validation'])
            a=fit_ensemble(p[tr].tolist(),y[tr],g[tr],cfg,deadline,42+k,(p[va].tolist(),y[va],g[va]))
            component=[probability_member(m,p[va].tolist()).tolist() for m in a['members']]
            avg=np.mean(component,axis=0);pred[va]=avg
            trace.append({'model_id':model,'stage':stage,'candidate':ci,'fold':k,'train_indices':tr.tolist(),'validation_indices':va.tolist(),
              'component_validation_probabilities':component,'ensemble_validation_probabilities':avg.tolist(),'artifact':a})
        included=np.isfinite(pred)
        if included.sum()!=sum(len(s['validation']) for s in splits):raise ValueError('Missing selection probabilities')
        scores.append(metrics(y[included],pred[included],g[included]))
    selected=choose(scores,grid)
    return selected,scores

def execute(approved_sha):
    packet=validate(approved_sha)
    launch=protected_identity(RUNTIME,approved_sha)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=launch['monotonic_anchor'];search=start+SEARCH_SECONDS;total=start+TOTAL_SECONDS
    rows=json.loads((RUNTIME/'prepared-private.json').read_text(encoding='utf-8'))['rows']
    frozen=json.loads((RUNTIME/'frozen-folds-private.json').read_text(encoding='utf-8'));trace=[];choices={};results={};oof=[];outerchoices={}
    for model,grid in ((QWEN,GRID),(GPT,GPT_GRID)):
        p,y,g=arrays([r for r in rows if r['model_id']==model])
        selected,scores=select(p,y,g,frozen[model]['full_selection'],'fullselection',search,trace,grid,model)
        choices[model]={'candidate':selected,'config':grid[selected],'scores':scores,'frozen_before_new_outer_predictions':True}
    choices[OLMO]={'candidate':None,'config':FIXED,'scores':None,'fixed_before_labels':True,'frozen_before_new_outer_predictions':True}
    write(RUNTIME/'frozen-full-choices-private.json',choices)
    for model in STUDY:
        sub=[r for r in rows if r['model_id']==model];p,y,g=arrays(sub)
        predicted=np.full(len(y),np.nan);baseline=np.full(len(y),np.nan);outerchoices[model]=[]
        grid=GRID if model==QWEN else GPT_GRID
        for k,f in enumerate(frozen[model]['outer']):
            tr=np.array(f['train']);va=np.array(f['validation'])
            if model==OLMO:ci=None;inner=None;config=FIXED
            else:ci,inner=select(p,y,g,f['inner'],'outer'+str(k),search,trace,grid,model);config=grid[ci]
            a=fit_ensemble(p[tr].tolist(),y[tr],g[tr],config,search,42+k)
            component=[probability_member(m,p[va].tolist()).tolist() for m in a['members']]
            predicted[va]=np.mean(component,axis=0);baseline[va]=np.average(y[tr],weights=weights(g[tr]))
            outerchoices[model].append({'fold':k,'candidate':ci,'scores':inner})
            trace.append({'model_id':model,'stage':'outerfit','fold':k,'candidate':ci,'train_indices':tr.tolist(),'validation_indices':va.tolist(),'artifact':a,'component_validation_probabilities':component,'ensemble_validation_probabilities':predicted[va].tolist()})
            oof.extend({'model_id':model,'row_index':int(i),'fold':k,'label':int(y[i]),'split_group':str(g[i]),'reasoning_effort':sub[i]['reasoning_effort'],'probability':float(predicted[i]),'baseline_probability':float(baseline[i])} for i in va)
        if not np.isfinite(predicted).all():raise ValueError('Incomplete OOF')
        results[model]={'oof':metrics(y,predicted,g),'baseline':metrics(y,baseline,g),'coin_expected_accuracy':.5,
          'conditional_cluster_bootstrap':intervals(y,predicted,g),'scope':'fixed descriptive repeated OOF' if model==OLMO else 'nested exploratory repeated v1 outer folds; final BA choice from full-data-CV only',
          'per_effort':{eff:metrics(y[mask],predicted[mask],g[mask]) for eff in sorted({r['reasoning_effort'] for r in sub}) for mask in [np.array([r['reasoning_effort']==eff for r in sub])]}}
        write(RUNTIME/'partial-diagnostics-private.json',{'traces':trace,'oof':oof,'outer_choices':outerchoices,'choices':choices,'results':results})
    write(RUNTIME/'execution-stage.json',{'stage':'refit_export'})
    artifacts={}
    for model in STUDY:
        p,y,g=arrays([r for r in rows if r['model_id']==model])
        artifacts[model]=fit_ensemble(p.tolist(),y,g,choices[model]['config'],total,42)
    write(RUNTIME/'full-heads-private.json',artifacts)
    write(RUNTIME/'diagnostics-private.json',{'traces':trace,'oof':oof,'outer_choices':outerchoices,'full_choices':choices,'results':results})
    verification=export(artifacts,packet,total)
    count=sum(len(t['artifact']['members']) for t in trace)+sum(len(a['members']) for a in artifacts.values())
    epochs=sum(len(m['curves']) for t in trace for m in t['artifact']['members'])+sum(len(m['curves']) for a in artifacts.values() for m in a['members'])
    post={'experiment_id':'balanced-per-model-length-v2-recovery-1','status':'POST_READY_UNREVIEWED','pre_packet_sha256':approved_sha,'code_sha256':sources(),
      'data_sha256':packet['data_sha256'],'fold_sha256':packet['fold_sha256'],'results':results,'final_choices':choices,
      'new_component_fit_count':count,'new_training_epochs':epochs,'refit_rows':{m:sum(r['model_id']==m for r in rows) for m in STUDY},
      'diagnostics_private_sha256':sha(RUNTIME/'diagnostics-private.json'),'full_heads_private_sha256':sha(RUNTIME/'full-heads-private.json'),'frozen_full_choices_private_sha256':sha(RUNTIME/'frozen-full-choices-private.json'),
      'export_verification':verification,'seconds':time.monotonic()-start,'local_accepted':False,'remote_submitted':False,'commit_created':False,
      'limits':['Reused outer folds after v1 inspected; exploratory, not independent confirmation.','Tiny per-model samples; conditional CI excludes init/tuning/source/multiplicity uncertainty.','BA selection may sacrifice ordinary accuracy; finalrefit generalization unmeasured; no plateau claim.','GPT efforts pooled with individual conflicting labels, residual semanticcluster dependence possible.','Skywork coin not guaranteed batch balance; DeepSeek no new estimate/fit/forward.','Remote competition container/backbone/upload untested.']}
    write(RUNTIME/'post-packet.json',post);write(PUBLIC/'result.json',{**post,'post_packet_sha256':sha(RUNTIME/'post-packet.json')})
    print(json.dumps({'post_packet':str(RUNTIME/'post-packet.json'),'sha256':sha(RUNTIME/'post-packet.json'),'fit_count':count}))

def export(artifacts,packet,deadline):
    if time.monotonic()>=deadline:raise TimeoutError('Export budget')
    if set(artifacts)!=set(STUDY):raise ValueError('Unexpected balanced head scope')
    folder=RUNTIME/'bundle';folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(packet['v1_main_zip']['path']) as z:
        for name in DEEP_FILES:
            dest=folder/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
    shutil.copyfile(ROOT/'research/balanced_per_model_length_v2_features.py',folder/'length_features.py')
    infer='import numpy as np\nfrom length_features import lengths,scale\n'+inspect.getsource(probability_member)+'\n'+inspect.getsource(probability)
    (folder/'length_inference.py').write_text(infer,encoding='utf-8')
    (folder/'skywork_coin.py').write_text('import hashlib\n'+inspect.getsource(coin),encoding='utf-8')
    clean={model:{'config':final['config'],'seeds':final['seeds'],'members':[{k:m[k] for k in ('config','seed','mean','sd','parameters')} for m in final['members']]} for model,final in artifacts.items()}
    write(folder/'length_heads.json',clean)
    solution="""import json
from pathlib import Path
from skywork_coin import coin
_ROOT=Path(__file__).parent
_HEADS=json.loads((_ROOT/'length_heads.json').read_text(encoding='utf-8'))
def are_robust(model_id,reasoning_effort,problems=None):
    if problems is None:problems=reasoning_effort;reasoning_effort='default'
    if not problems:return []
    if model_id=='Skywork/Skywork-OR1-Math-7B':return coin(model_id,reasoning_effort,problems)
    if model_id in _HEADS:
        from length_inference import probability
        return [bool(p>=.5) for p in probability(_HEADS[model_id],problems)]
    if model_id=='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B':
        from retained_deepseek_solution import are_robust as retained
        return retained(model_id,reasoning_effort,problems)
    raise ValueError('Unknown official model_id')
"""
    (folder/'solution.py').write_text(solution,encoding='utf-8')
    retained={n:sha(folder/n) for n in DEEP_FILES}
    if retained!=packet['v1_main_zip']['members_sha256']:raise ValueError('Retained DeepSeek bytes changed')
    expected=set(DEEP_FILES)|{'solution.py','length_features.py','length_inference.py','length_heads.json','skywork_coin.py'}
    files={str(p.relative_to(folder)).replace('\\','/'):p for p in folder.rglob('*') if p.is_file()}
    if set(files)!=expected:raise ValueError('Bundle privacy allowlist mismatch')
    from research.balanced_per_model_length_v2_predictor import LengthNetwork
    import torch
    errors={};fixture=['x','α'*100,'a '*1000]
    for model,final in artifacts.items():
        errors[model]=[]
        for member in final['members']:
            net=LengthNetwork(member['config']['hidden'])
            with torch.no_grad():
                for parameter,array in zip(net.parameters(),member['parameters']):parameter.copy_(torch.tensor(array))
                x=torch.from_numpy(scale(lengths(fixture),np.array(member['mean']),np.array(member['sd'])))
                expected_p=torch.sigmoid(net(x)).numpy()
            error=float(np.max(np.abs(expected_p-probability_member(member,fixture))))
            if error>1e-6:raise ValueError('New head synthetic export parity')
            errors[model].append(error)
    fixturecode="""import importlib.util,pathlib,sys,types
p=pathlib.Path(sys.argv[1]);sys.path.insert(0,str(p))
spec=importlib.util.spec_from_file_location('exported',p/'solution.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
a=['x','α'*100,'a '*1000]
for model in ('Qwen/Qwen3.5-4B','allenai/Olmo-3-7B-Think','openai/gpt-oss-120b','Skywork/Skywork-OR1-Math-7B'):
 for effort in ('default','low','medium','high'):
  result=s.are_robust(model,effort,a);assert result==s.are_robust(model,effort,a) and len(result)==3 and all(type(v) is bool for v in result)
  assert result==list(reversed(s.are_robust(model,effort,list(reversed(a)))))
  assert result==s.are_robust(model,effort,a[:1])+s.are_robust(model,effort,a[1:])
 assert s.are_robust(model,[])==[] and s.are_robust(model,a)==s.are_robust(model,'default',a)
deep=types.ModuleType('retained_deepseek_solution');deep.are_robust=lambda model,effort,problems:[False]*len(problems);sys.modules['retained_deepseek_solution']=deep
assert s.are_robust('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','default',a)==[False]*3
print('New heads/coin synthetic fixtures and retained DeepSeek dispatch stub passed')
"""
    cleanfolder=RUNTIME/'clean-import-check';cleanfolder.mkdir(exist_ok=True);script=cleanfolder/'check.py';script.write_text(fixturecode,encoding='utf-8')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='');env.pop('PYTHONPATH',None)
    checked=subprocess.run([sys.executable,str(script),str(folder)],cwd=cleanfolder,env=env,capture_output=True,text=True,timeout=min(60,max(1,deadline-time.monotonic())))
    if checked.returncode:raise ValueError('Export interface failure: '+checked.stderr[-1000:])
    target=RUNTIME/'balanced-per-model-length-v2-recovery-1-main.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):z.write(p,name)
    small=RUNTIME/'balanced-per-model-length-v2-recovery-1-small.zip'
    with zipfile.ZipFile(small,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):z.write(p,name)
        z.writestr('small.txt','')
    verification={'main_zip':{'path':str(target),'sha256':sha(target),'bytes':target.stat().st_size},'small_zip':{'path':str(small),'sha256':sha(small),'bytes':small.stat().st_size},'retained_deepseek_members_byte_identical':retained,
      'new_component_numpy_torch_maxabs':errors,'newhead_and_coin_synthetic_interfaces':True,'retained_deepseek_dispatch_stub':True,'no_raw_data_labels_oof_in_zip':True,
      'skywork_coin_domain':'aimo-skywork-coin-v2;seed=20261006 NUL','skywork_quality_estimate':None,'remote_tested':False}
    write(RUNTIME/'export-verification.json',verification)
    return verification

def supervise(approved_sha):
    packet=validate(approved_sha)
    receipt_path=RUNTIME/'launch-receipt.json'
    if receipt_path.exists() or (RUNTIME/'post-packet.json').exists():raise ValueError('Attempt exists; no automatic retry')
    write(RUNTIME/'execution-stage.json',{'stage':'search'})
    with (RUNTIME/'stdout.txt').open('w',encoding='utf-8') as stdout,(RUNTIME/'stderr.txt').open('w',encoding='utf-8') as stderr:
        process,receipt=start_protected_child(RUNTIME,approved_sha,['-m','research.balanced_per_model_length_v2_experiment','execute','--approved-pre-packet-sha',approved_sha],packet['code_sha256'],SEARCH_SECONDS,TOTAL_SECONDS,stdout,stderr)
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
        write(PUBLIC/'failure-receipt.json',{k:v for k,v in receipt.items() if k!='launch_nonce'});raise RuntimeError('Stopped attempt; preserve all files and request fresh review, no retry')
    print(json.dumps({k:v for k,v in receipt.items() if k!='launch_nonce'}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','execute']);parser.add_argument('--approved-pre-packet-sha')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif not args.approved_pre_packet_sha:parser.error('Fresh root PRE gate SHA required')
    elif args.action=='run':supervise(args.approved_pre_packet_sha)
    else:execute(args.approved_pre_packet_sha)

if __name__=='__main__':main()
