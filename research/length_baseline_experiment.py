"""One reviewed CPU length-only series on frozen 426 cases / 72 families.

prepare has no fit or prediction. run requires the exact reviewed packet hash.
Historical fivefold memberships are explicit controls, never replacements for
the frozen main tenfold study. Test is already exposed: all claims exploratory.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from research.length_baseline_support import (ROOT,CACHE,STUDY,CODE,Deadline,code_hashes,digest,read,save,prepare_data,rows_for)
from research.length_baseline_features import features,family_arrays,training_arrays
from research.length_baseline_predictor import predict


def logistic(subset='both',unit='family',transform='log',C=1.,scaled=True,solver='liblinear'):
    return dict(model='logistic',subset=subset,unit=unit,transform=transform,C=C,scaled=scaled,solver=solver)


def candidates():
    lr=[logistic(s,u,t,c) for s in ('response','prompt','both')
        for u in ('family','case_equal_family') for t in ('raw','log','log_quadratic') for c in (.01,.1,1.,10.,100.)]
    mlp=[dict(model='mlp',subset=s,unit='family',transform='log',scaled=True,hidden=h,lr=l,epochs=e)
         for s in ('response','prompt','both') for h in (4,8) for l in (.003,.03) for e in (50,200)]
    return lr,mlp


def fixed_configs():
    return {f'fixed_{s}_{u}':logistic(s,u) for s in ('response','prompt','both')
            for u in ('family','case_equal_family','case_unweighted')}


def historical_splits(rows,k,reserve):
    ids=sorted({r['family_id'] for r in rows}); labels=np.array([next(r['label'] for r in rows if r['family_id']==f) for f in ids])
    out=[]
    for fold,(a,b) in enumerate(StratifiedKFold(k,shuffle=True,random_state=42).split(ids,labels),1):
        tr,val=train_test_split([ids[i] for i in a],test_size=reserve,stratify=labels[a],random_state=42+fold)
        out.append(dict(fold=fold,train=tr,validation=val,test=[ids[i] for i in b]))
    return out


def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);a=p[y==1];b=p[y==0]
    auc=float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b)))
    order=np.argsort(-p,kind='stable'); sy=y[order]
    # Group ties so AP matches sklearn's threshold convention.
    ends=np.r_[np.where(np.diff(p[order])!=0)[0],len(p)-1]
    tp=np.cumsum(sy)[ends]; precision=tp/(ends+1); increments=np.diff(np.r_[0,tp])
    ap=float((precision*increments).sum()/y.sum())
    q=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
    return dict(AUROC=auc,logloss=float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),AP=ap,
                Brier=float(((p-y)**2).mean()),balanced_accuracy=float(((a>=.5).mean()+(b<.5).mean())/2))


def family_points(rows,p):
    ids,x,y=family_arrays(rows,np.asarray(p)[:,None]);return ids,y,x[:,0]


def audit_splits(rows,splits):
    families={r['family_id'] for r in rows}; all_test=[]
    for s in splits:
        parts=[set(s[k]) for k in ('train','validation','test')]
        if set.union(*parts)!=families or any(parts[i]&parts[j] for i in range(3) for j in range(i)):
            raise ValueError('Split leakage/coverage')
        all_test.extend(s['test'])
    if len(all_test)!=len(families) or set(all_test)!=families: raise ValueError('OOF family coverage')


def synthetic_checks():
    rows=[dict(family_id='a',label=0,response_tokens=9,prompt_tokens=2),
          dict(family_id='a',label=0,response_tokens=99,prompt_tokens=3),
          dict(family_id='b',label=1,response_tokens=999,prompt_tokens=4)]
    config=logistic('response','case_equal_family')
    a,y,w,m,s=training_arrays(rows,config)
    assert np.allclose(w,[.5,.5,1]) and np.isclose(w.sum(),2)
    assert np.isclose(m[0],(.5*np.log(10)+.5*np.log(100)+np.log(1000))/2)
    ids,fy,p=family_points(rows,[.2,.8,.9]);assert ids==['a','b'] and np.allclose(p,[.5,.9])
    from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
    yy=np.array([0,1,0,1,1]);pp=np.array([.5,.5,.3,.5,.9]);out=metrics(yy,pp)
    assert np.isclose(out['AUROC'],roc_auc_score(yy,pp)) and np.isclose(out['AP'],average_precision_score(yy,pp))
    assert np.isclose(out['logloss'],log_loss(yy,pp))
    return dict(family_weights=True,mean_of_log_lengths=True,probability_mean=True,tied_AP_AUROC=True,no_fit=True)


def prepare():
    data=prepare_data();audit_splits(data['rows'],data['folds']);lr,mlp=candidates()
    historical=historical_splits(data['rows'],5,.2);audit_splits(data['rows'],historical)
    control10=historical_splits(data['rows'],10,.2);audit_splits(data['rows'],control10)
    save(CACHE/'control-splits.json',dict(historical5=historical,old_reserve10=control10))
    packet=dict(id='length-baseline-study-v1',goal='Length-only family robustness; controlled protocol attribution and train-only nested search.',
        data=dict(cases=426,families=72,positive_families=36,freeze_sha256=data['source_freeze_sha256'],
                  private_path=str(CACHE/'length-data.json'),private_sha256=digest(CACHE/'length-data.json'),
                  features='Only generated response and prompt token counts from frozen checked metadata; no H5/geometry/output metrics/content',
                  labels='Existing historical labels unchanged',prior_cases=417,prior_exposure='Exploratory exposed corpus, not pristine confirmation'),
        code_paths=[str(p) for p in CODE],code_hashes=code_hashes(),
        splits=dict(primary='Exactly frozen10outerfolds and original56/57innertrain;8validation unused in fitting/selection;7/8outertest',
                    inner='Stratified3fold families seed4303 wholly within originalinnertrain; each candidate refit on full originalinnertrain',
                    controls='Separate reconstructed historical5outerfoldsseed42/20%reserve;10fold20%reserve controls. Frozen10fold never changed.',
                    private_split_path=str(CACHE/'control-splits.json'),private_split_sha256=digest(CACHE/'control-splits.json')),
        fixed=fixed_configs(),logistic_candidates=lr,mlp_candidates=mlp,
        attribution=['Fixed3featuresets x3trainunits atlog1p/C1/liblinear/scale',
                     'Response-case scaling off/on and lbfgs/liblinear on frozen10fold',
                     'Both-family scaling off/on and lbfgs/liblinear on frozen10fold',
                     '417vs426 retrained responsecasehistorical and bothfamily current models atsame frozen10fold/config',
                     'Historical5fold417/426 responsecase unscaledlbfgsC1; separate10fold20%reserve426; frozen10fold12%reserve426'],
        training=dict(family='Mean transformedcasefeatures then onefamilylabel, broadcastprobability to cases',
                      case_equal_family='Eachcase weight1/familycount; train moments weighted likewise; weights sumtrainfamilies, nottraincases',
                      case_unweighted='Onecaseweight1; case moments; caseprediction then meanprobabilitywithin family',
                      scaling='Trainweightedmean/SD floor1e-3; zclip[-20,20]. Raw/log/log+square fixed before family averaging.',
                      logistic='L2C.01/.1/1/10/100;liblinearinterceptpenalized;maxiter5000;nonconvergence stops',
                      mlp='Family only;1tanhhidden4/8;Adamfullbatchlr.003/.03;50/200fixedepochs;alpha.01;seed42;noearlystopping;epochcapwarningexpected'),
        selection='Lowest mean innerfamilylogloss; deterministiccandidateorder ties. Report nestedlogistic,nestedMLP,nestedoverall. Nooutertestselection.',
        metrics=dict(primary=['pooledfamilyAUROC','pooledfamilylogloss'],secondary=['AP','Brier','balanced_accuracy@.5','meanfoldfamilyallmetrics','pooledcaseallmetrics','meanfoldcaseallmetrics'],
                     aggregation='Family scoremeancaseprobabilities; familymeans feature model sameprobability broadcast; case metrics duplicatefamily labels and aresecondary',
                     CI='2000stratifiedfamilybootstrap draws; fixedpredictions conditional95% intervals allfamilymetrics; pairedprimarydeltasvsfixedbothfamily; no retraining uncertainty/multiplicity correction',
                     historical='.594077 historicalmeanfoldCASE AUROC versus .677469 pooledFAMILY: differentunit,aggregation,features,datafolds/traingroups/scaling/solver; report factors separately, order-dependent attribution'),
        budget=dict(cpu_only=True,hard_seconds=900,cooperative_seconds=890,logistic_nested_fits=2700,mlp_nested_fits=720,
                    outer_selected_fits_max=30,estimated_total_fits_below=3800,expected_seconds='60-300 estimated, no measured pilot before gate',
                    stop='Leakage,nonfinite,logisticnonconvergence orbudget:stop and preservefailure;noGPU/download/paidcompute'),
        privacy='Only aggregates/config/codehashespublic. Membership/OOF/foldIDs/innerpredictions/splits remain ignored.runtime.',
        checks=synthetic_checks(),runtime=dict(python=sys.version,numpy=np.__version__))
    save(CACHE/'neutral-pre-review-packet.json',packet)
    print(json.dumps(dict(packet=str(CACHE/'neutral-pre-review-packet.json'),sha256=digest(CACHE/'neutral-pre-review-packet.json'),checks=packet['checks'])))


def summarize(rows,points,splits,reference,deadline):
    p=np.array([points[r['case_id']] for r in rows]);ids,y,fp=family_points(rows,p)
    fold=[]
    for s in splits:
        ix=[i for i,r in enumerate(rows) if r['family_id'] in set(s['test'])]
        _,fy,fs=family_points([rows[i] for i in ix],p[ix])
        fold.append(dict(fold=s['fold'],family=metrics(fy,fs),case=metrics([rows[i]['label'] for i in ix],p[ix])))
    observed=metrics(y,fp); draws={k:[] for k in observed};paired={k:[] for k in ('AUROC','logloss')}
    refp=family_points(rows,np.array([reference[r['case_id']] for r in rows]))[2] if reference else None
    rng=np.random.default_rng(4242);positive=np.flatnonzero(y==1);negative=np.flatnonzero(y==0)
    for iteration in range(2000):
        if iteration%200==0:deadline.check()
        ix=np.r_[rng.choice(positive,len(positive)),rng.choice(negative,len(negative))]
        v=metrics(y[ix],fp[ix])
        for k in draws:draws[k].append(v[k])
        if refp is not None:
            rv=metrics(y[ix],refp[ix])
            for k in paired:paired[k].append(v[k]-rv[k])
    return dict(cases=len(rows),families=len(ids),pooled_family=observed,pooled_case=metrics([r['label'] for r in rows],p),
                mean_fold_family={k:float(np.mean([f['family'][k] for f in fold])) for k in observed},
                mean_fold_case={k:float(np.mean([f['case'][k] for f in fold])) for k in observed},fold_metrics=fold,
                conditional_family_bootstrap95={k:np.quantile(v,[.025,.975]).tolist() for k,v in draws.items()},
                paired_primary_delta_vs_fixed_both_family95={k:np.quantile(v,[.025,.975]).tolist() for k,v in paired.items()} if refp is not None else {},
                bootstrap_repeats=2000)


def run(gate):
    packet_path=CACHE/'neutral-pre-review-packet.json';packet=read(packet_path)
    if digest(packet_path)!=gate or code_hashes()!=packet['code_hashes']:
        raise ValueError('Reviewed packet/code hash gate mismatch')
    data_path=CACHE/'length-data.json';split_path=CACHE/'control-splits.json'
    if digest(data_path)!=packet['data']['private_sha256'] or digest(split_path)!=packet['splits']['private_split_sha256']:
        raise ValueError('Reviewed data/splits changed')
    data=read(data_path);controls=read(split_path);rows=data['rows'];splits=data['folds'];deadline=Deadline()
    records=[];attempts=[];all_points={};strategies={};selections=[]
    def fit(tr,te,cfg,context):
        deadline.check();started=time.monotonic();p,receipt=predict(tr,te,cfg)
        item=dict(context=context,config=cfg,receipt=receipt,seconds=time.monotonic()-started,
                  train_families=sorted({r['family_id'] for r in tr}),test_families=sorted({r['family_id'] for r in te}),
                  predictions=[dict(case_id=r['case_id'],family_id=r['family_id'],label=r['label'],probability=float(v)) for r,v in zip(te,p)])
        attempts.append(item)
        with (CACHE/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
        return p
    def arm(name,armrows,armsplits,cfg):
        points={}
        for s in armsplits:
            tr=rows_for(armrows,s['train']);te=rows_for(armrows,s['test'])
            p=fit(tr,te,cfg,dict(arm=name,outer=s['fold'],stage='fixed'))
            points.update({r['case_id']:float(v) for r,v in zip(te,p)})
            records.extend(dict(arm=name,fold=s['fold'],case_id=r['case_id'],family_id=r['family_id'],label=r['label'],probability=float(v)) for r,v in zip(te,p))
        all_points[name]=points;strategies[name]=dict(rows=armrows,splits=armsplits,config=cfg)
    try:
        CACHE.mkdir(parents=True,exist_ok=True)
        if (CACHE/'attempts.jsonl').exists():raise ValueError('Existing run; no silent overwrite/retry')
        for name,cfg in fixed_configs().items():arm(name,rows,splits,cfg)
        for scaled,solver in ((False,'lbfgs'),(False,'liblinear'),(True,'lbfgs')):
            for subset,unit in (('response','case_unweighted'),('both','family')):
                arm(f'control_{subset}_{unit}_scale{int(scaled)}_{solver}',rows,splits,logistic(subset,unit,scaled=scaled,solver=solver))
        oldrows=[r for r in rows if r['case_id'] in set(data['prior_417_case_ids'])]
        for subset,unit,scaled,solver in (('response','case_unweighted',False,'lbfgs'),('both','family',True,'liblinear')):
            arm(f'matched417_{subset}_{unit}',oldrows,splits,logistic(subset,unit,scaled=scaled,solver=solver))
        oldcfg=logistic('response','case_unweighted',scaled=False,solver='lbfgs')
        arm('historical5_417',oldrows,controls['historical5'],oldcfg)
        arm('historical5_426',rows,controls['historical5'],oldcfg)
        arm('oldreserve10_426',rows,controls['old_reserve10'],oldcfg)
        lr,mlp=candidates()
        for name in ('nested_logistic','nested_mlp','nested_overall'):
            all_points[name]={};strategies[name]=dict(rows=rows,splits=splits,config='Selectedwithintrain3familyCV')
        for s in splits:
            tr=rows_for(rows,s['train']);te=rows_for(rows,s['test']);inner=historical_splits_inner(tr)
            ranked=[]
            for index,cfg in enumerate(lr+mlp):
                losses=[]
                for j,(a,b) in enumerate(inner,1):
                    p=fit(a,b,cfg,dict(outer=s['fold'],candidate=index,inner=j,stage='nested'))
                    _,iy,ip=family_points(b,p);losses.append(metrics(iy,ip)['logloss'])
                ranked.append(dict(index=index,config=cfg,mean_inner_family_logloss=float(np.mean(losses)),inner_losses=losses))
            chosen={name:min([v for v in ranked if name=='nested_overall' or v['config']['model']==name.removeprefix('nested_')],
                            key=lambda v:(v['mean_inner_family_logloss'],v['index'])) for name in ('nested_logistic','nested_mlp','nested_overall')}
            for name,winner in chosen.items():
                p=fit(tr,te,winner['config'],dict(arm=name,outer=s['fold'],stage='selected_refit'))
                all_points[name].update({r['case_id']:float(v) for r,v in zip(te,p)})
                records.extend(dict(arm=name,fold=s['fold'],case_id=r['case_id'],family_id=r['family_id'],label=r['label'],probability=float(v)) for r,v in zip(te,p))
            selections.append(dict(outer_fold=s['fold'],candidates=ranked,winners=chosen))
            save(CACHE/'selections.json',selections)
            print(f"nested outer {s['fold']}/10 complete; {time.monotonic()-deadline.start:.1f}s",flush=True)
        with (CACHE/'oof.jsonl').open('w',encoding='utf-8') as f:
            for r in records:f.write(json.dumps(r,allow_nan=False)+'\n')
        result=dict(id=packet['id'],status='completed_pending_independent_review',protocol=packet,
                    results={},selections=[dict(outer_fold=s['outer_fold'],winners=s['winners']) for s in selections])
        for name,item in strategies.items():
            if len(all_points[name])!=len(item['rows']):raise ValueError('OOF incomplete/duplicate')
            result['results'][name]=summarize(item['rows'],all_points[name],item['splits'],
                    all_points['fixed_both_family'] if item['splits']==splits else None,deadline)
            result['results'][name]['config']=item['config']
        result.update(wall_seconds=time.monotonic()-deadline.start,actual_fits=len(attempts),code_hashes=code_hashes(),
                      packet_sha256=gate,private_oof_sha256=digest(CACHE/'oof.jsonl'),private_attempts_sha256=digest(CACHE/'attempts.jsonl'),
                      limits='Exploratory exposed corpus. Conditional CI excludes retraining and tuning uncertainty. Global best outer AUROC is posthoc; selection uses only inner family logloss.')
        save(STUDY/'result.json',result)
        save(CACHE/'neutral-post-review-packet.json',dict(result_path=str(STUDY/'result.json'),result_sha256=digest(STUDY/'result.json'),
             code_paths=packet['code_paths'],code_hashes=code_hashes(),data_path=str(data_path),data_sha256=digest(data_path),
             oof_path=str(CACHE/'oof.jsonl'),oof_sha256=digest(CACHE/'oof.jsonl'),attempts_path=str(CACHE/'attempts.jsonl'),
             attempts_sha256=digest(CACHE/'attempts.jsonl'),selections_path=str(CACHE/'selections.json'),
             goal=packet['goal'],method=packet,claims='No accepted conclusions before independent review'))
        print(json.dumps(dict(status=result['status'],seconds=result['wall_seconds'],fits=len(attempts),post_packet=str(CACHE/'neutral-post-review-packet.json'))))
    except Exception as exc:
        save(CACHE/'failure.json',dict(error=str(exc),elapsed=time.monotonic()-deadline.start,completed_fits=len(attempts)))
        raise


def historical_splits_inner(rows):
    ids=sorted({r['family_id'] for r in rows});labels=[next(r['label'] for r in rows if r['family_id']==f) for f in ids]
    return [(rows_for(rows,[ids[i] for i in a]),rows_for(rows,[ids[i] for i in b]))
            for a,b in StratifiedKFold(3,shuffle=True,random_state=4303).split(ids,labels)]


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','launch']);parser.add_argument('--gate')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='run':run(args.gate)
    else:
        if not args.gate:raise ValueError('Gate required')
        try:subprocess.run([sys.executable,'-m','research.length_baseline_experiment','run','--gate',args.gate],cwd=ROOT,timeout=900,check=True)
        except subprocess.TimeoutExpired:
            save(CACHE/'hard-timeout.json',dict(status='stopped_budget',hard_seconds=900));raise
