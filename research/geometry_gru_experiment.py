"""Exploratory frozen 426-case / 72-family geometry-to-GRU study.

Before review: python -m research.geometry_gru_experiment checkpoint
After root accepts review: python -m research.geometry_gru_support --supervise --device cuda
This module never tunes on outer test; all attempts are kept privately.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import random
import time
from collections import defaultdict
from contextlib import contextmanager

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(key,"8")

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from research import geometry_gru_features as features
from research import geometry_gru_predictor as predictor
from research.geometry_gru_support import (CACHE, CHANNELS, CODE, ROOT, STUDY, Limit,
                                         code_hashes, digest, read, require_review,
                                         rows_for, save, verify_snapshot, wait_to_deadline,
                                         preserve_timeout_partial, mark_interrupted_attempts,
                                         require_runtime_job_approval)

PROTOCOL = dict(
    id="geometry-gru-study-v2",question="Stored prompt/generated geometry sequences predict historical family robustness?",
    units="72 independent families;426 observed cases. Case probabilities averaged within family before primary metrics.",
    primary_metrics=["pooled family AUROC","pooled family logloss"],secondary_metrics=["AP","Brier","balanced_accuracy@0.5","mean-fold family AUROC","row metrics exploratory"],
    snapshot="426cases and their actual SHA verified on extraction;72familylabels and existing10outerfolds seed42 unchanged. Corpus growth ignored.",
    prior_test_exposure="This corpus and outer folds have already been repeatedly inspected: all evidence is exploratory, not pristine confirmation.",
    split="Existing innertrain56/57, validation8 and outertest7/8 families unchanged. Grouped inner k=2,3,5 entirely within existing innertrain. Existing8validation only choose trained checkpoint/combination; never outertest.",
    sequence="Generated geometry primary: ALL tokens including whitespace/service/EOS and36blocks. Explicit prompt-only and prompt+generated learned32 arms. No phase/Q/content mask, no truncation, no temporal downsampling, no TBPTT.",
    transforms="Fixed sign(x)*log1p(abs(x)); equal-family/equal-case token mean/cov fit on train. Scale>=1e-3. Raw/learned/L1 zscoresclip[-20,20]. PCA fits unclipped standardized train moments then its outputclips[-20,20]. Clipping logged. L1 supervised on train family means only,C1,max32/64nonzero coordinates. No-feature L1 becomes constant-input control.",
    architecture="Full468->optional jointly learned linear8/16/32/64->oneGRU layer->final hidden->linear1logit. Singles36,pairs72,triples108 without compression. Adam,BCE inverse-case loss coefficients summing equally per family; per-case updates/gradientclip do not guarantee equal optimizer influence. Gradnormclip1.0,batch1fullcase.",
    fixed="hidden8,lr.001,3epochs; all13single channels; all468 raw; learned8/16/32/64; PCA16/32/64; L1max32/64; prompt and prompt+generated learned32; output3GRU and family length/tabular baselines.",
    combinations="All78pairs+286triples screened by cheap family logistic means/SD in3groupfolds within innertrain independently for eachouterfold. Top2each then full3epochGRU oninnertrain;8validation chooses bestpair andbesttriple. Also report all13single fixed OOF, no post-hoc global winner claim.",
    tuning="Generated learned32 successivehalving:9(h8/16/32 x lr.0003/.001/.003). Groupk2 all9max1epoch; k3best2max2epochs checkpoints1/2; k5best1max4epochs checkpoints1/2/4. Select meanfamilylogloss acrossgroupfolds;earlypruning biasesagainstslowlearning andstagesconfoundk/epochbudgets. Final trained on originalinnertrain,checkpointchosenbygroupCV,8validationdiagnostic only.No outertrain+validationrefit.",
    stability="Nested winner refit on same innertrain with initialization/order seeds42,142,242; not reselecting hyperparameters. Fixed arms seed42. Familystratifiedpairedbootstrap up to2000 within remaining24h, actual repeatcount and precision reported; conditional on exploratory frozen corpus/models, not full training uncertainty.",
    budget=dict(hard_hours=24,absolute_deadline_unix=1790868791.0544856,deadline_source="Originalv1supervisor; no extension forv2",
                gpu_fits="sequential; no other GPU processes touched",maximum_gpu_training_trajectories=621,already_completed_v1_runtime_pilots=2,
                runtime_pilot_trajectories=1,fixed_arm_trajectories=260,combination_trajectories=40,nested_search_trajectories=290,selected_seed_trajectories=30,
                maximum_fit_epochs=1521,main_series_maximum_fit_epochs=1520,
                tabular_combination_fits=10920,runtime_pilot="Reusev1raw468/learned32h8 measurements; new reviewed1epochlearned32h32 firstinnertrain, no outertest. Forecast max measuredfulltrain epoch×1520×1.15+1500s CPU/aggregation allowance; heuristic,notupperbound;mustfitremainingoriginaldeadline.",
                ram_cache_mib_per_fit=256,gpu_min_free_mib_before_fit=2500),
    baselines="Length(log1p prompt/gen tokens), simple familytabular(all468signedlogmeans+SD+length) and output3fullGRU freshly fit on identical426membership/folds. Prior417numbers onlyhistoricalcontext; report matched417subset fromnewOOF separately without directoldpairedinference.",
    stop="Leakage,NaN/Inf,OOM or24hcap: stop and preserve attempts. Substantive method changes require new pre-run review.",
    privacy="Activation caches, source membership,case predictions,foldIDs,models,per-family scores remain ignored.runtime. Public report only aggregates/configs/code hashes.",
)

# Resource-only revision after an unexplained process exit; model selection stays fixed.
PROTOCOL["stability"]="Nested winner refit with seed42 only. Secondary seeds142/242 removed before resume solely for remaining-budget feasibility; no seed-stability estimate. Other fixed arms seed42; same conditional family bootstrap."
PROTOCOL["budget"].update(maximum_gpu_training_trajectories=601,selected_seed_trajectories=10,
    maximum_fit_epochs=1441,main_series_maximum_fit_epochs=1440,
    runtime_pilot="Reuse all three completed pilots. Token-weighted remaining nested train/prediction workload at worst measured fulltrain epoch rate,2s/fitsetup,+15%,CPU1500s,required1800s margin; heuristic not upper bound. Same original absolute deadline.",
    resumed_interrupted_fit="Single interrupted trajectory may restart under a new attempt ID; logical trajectory cap601,actual starts at most602 including preserved partial attempt; no bitwise continuation.")
PROTOCOL["fixed"]="hidden8,lr.001,3epochs; all13single channels; all468raw; learned16/32/64;PCA32/64;L1max32;familylength/tabularbaselines. Six optional preset ablations removed solely for remaining-budget feasibility before resume."
PROTOCOL["resource_removed_arms"]=["prompt_learned32","prompt_generated_learned32","output3_gru","learned8","pca16","l1max64"]
PROTOCOL["sequence"]="Generated geometry only: ALL tokens including whitespace/service/EOS and36blocks. No phase/Q/content mask, truncation, temporal downsampling or TBPTT. Optional prompt-only/prompt+generated/output controls are not executed in revised resource scope."
PROTOCOL["baselines"]="Length(log1p prompt/gen tokens) and familytabular(all468signedlogmeans+SD+length) on identical426membership/folds. Output3GRU optional control not executed. Prior417numbers historical only; matched417subset fromnewOOF separately without directoldpairedinference."
PROTOCOL["budget"].update(maximum_gpu_training_trajectories=541,fixed_arm_trajectories=200,
    maximum_fit_epochs=1261,main_series_maximum_fit_epochs=1260,
    resumed_interrupted_fit="Interrupted single_ra restarts under new attempt ID;541logicaltrajectories,atmost542actualstarts including one preserved partial; no bitwise continuation.")


def fixed_arms():
    arms=[]
    for c,name in enumerate(CHANNELS):
        arms.append(dict(name="single_"+name,mode="raw",channels=[c]))
    arms.append(dict(name="all_raw468",mode="raw"))
    for d in (16,32,64):
        arms.append(dict(name=f"learned{d}",mode="learned",compression=d))
    for d in (32,64):
        arms.append(dict(name=f"pca{d}",mode="pca",compression=d))
    for d in (32,):
        arms.append(dict(name=f"l1max{d}",mode="l1",compression=d,l1_C=1.))
    for arm in arms:
        arm.update(hidden=8,lr=.001,epochs=3)
    return arms


def inner_folds(rows,k):
    families=sorted({r["family_id"] for r in rows})
    labels=np.array([int(next(r for r in rows if r["family_id"]==f)["historical_robust"]=="True") for f in families])
    result=[]
    for i,(a,b) in enumerate(StratifiedKFold(k,shuffle=True,random_state=4200+k).split(families,labels),1):
        train,val=rows_for(rows,[families[j] for j in a]),rows_for(rows,[families[j] for j in b])
        assert not {r["family_id"] for r in train}&{r["family_id"] for r in val}
        result.append((i,train,val))
    return result


def log_attempt(value):
    path=CACHE/"attempts.jsonl";path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n")


@contextmanager
def attempt_scope(meta,path=None,append=True):
    path=path or CACHE/"attempts"/(meta["attempt_id"]+".json")
    if path.exists():
        raise RuntimeError(f"Refuse to overwrite prior attempt: {path}")
    meta.update(status="started",history=meta.get("history",[]))
    save(path,meta)
    if append:
        log_attempt({k:v for k,v in meta.items() if k not in ("transform","clipped_coordinates_by_case")})
    try:
        yield meta
    except BaseException as exc:
        meta.update(status="failed",error_type=type(exc).__name__,error=str(exc))
        save(path,meta)
        if append:
            log_attempt({k:v for k,v in meta.items() if k not in ("transform","clipped_coordinates_by_case")})
        raise
    else:
        meta["status"]="completed";save(path,meta)
        if append:
            log_attempt({k:v for k,v in meta.items() if k not in ("transform","clipped_coordinates_by_case")})


def fit_receipt(train,val,config,seed,checkpoints):
    return dict(config=config,seed=seed,train_families=sorted({r["family_id"] for r in train}),
                validation_families=sorted({r["family_id"] for r in val}),
                checkpoints=sorted(checkpoints or [config["epochs"]]),
                input_sha256=digest(CACHE/"input-freeze.json"))


def find_fit(attempt_id,receipt):
    """Reuse only a completed exact-contract trajectory; interrupted starts get new IDs."""
    paths=[CACHE/"attempts"/(attempt_id+".json")]+sorted((CACHE/"attempts").glob(attempt_id+"-restart*.json"))
    existing=[(path,read(path)) for path in paths if path.exists()]
    for path,meta in existing:
        for key in ("config","seed","train_families","validation_families"):
            if meta.get(key)!=receipt[key]:
                raise ValueError("Resume fit contract differs: "+key)
        if meta.get("fit_receipt") is not None and meta["fit_receipt"]!=receipt:
            raise ValueError("Resume fit receipt differs")
        if meta.get("status")=="failed":
            raise RuntimeError("Failed predictor attempt requires root diagnosis; no automatic retry")
        if meta.get("status")=="completed":
            return path,meta,True
    path=CACHE/"attempts"/(attempt_id+".json") if not existing else CACHE/"attempts"/f"{attempt_id}-restart{len(existing)}.json"
    if existing:
        log_attempt(dict(status="restart_after_unknown_process_exit",original_attempt_id=attempt_id,
                         new_attempt_id=path.stem,prior_attempt_paths=[str(p) for p,_ in existing],
                         fit_receipt=receipt,code_hashes=code_hashes(),
                         bitwise_continuation=False,reason="No saved optimizer/RNG for interrupted legacy attempt; restart only this trajectory"))
    return path,None,False


def fit(train,val,config,device,seed,limit,attempt_id,checkpoints=None):
    receipt=fit_receipt(train,val,config,seed,checkpoints)
    path,prior,completed=find_fit(attempt_id,receipt)
    checkpoint=CACHE/"fit-checkpoints"/(path.stem+".pt")
    if completed:
        if not checkpoint.exists():
            raise RuntimeError("Completed legacy fit lacks model checkpoint; reuse its persisted OOF instead")
        cached=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if prior.get("checkpoint_sha256")!=digest(checkpoint):
            raise ValueError("Cached model checkpoint SHA mismatch")
        if cached["fit_receipt"]!=receipt or cached["attempt_id"]!=path.stem:
            raise ValueError("Cached model fit identity mismatch")
        model,_=predictor.init_model(config,cached["state"],device,seed)
        model.load_state_dict(cached["model"])
        return model,cached["state"],prior["history"],cached["snapshots"],prior
    attempt_id=path.stem
    if len(list((CACHE/"attempts").glob("*.json")))>=542:
        raise RuntimeError("Reviewed maximum542actualGPUstarts reached; stop")
    started=time.monotonic()
    meta=dict(attempt_id=attempt_id,config=config,seed=seed,train_families=sorted({r["family_id"] for r in train}),
              validation_families=sorted({r["family_id"] for r in val}),history=[],stage="resource_check",epoch=0,
              fit_receipt=receipt,code_hashes=code_hashes())
    history=meta["history"];snapshots={}
    with attempt_scope(meta):
        limit.check()
        if device=="cuda":
            free,_=torch.cuda.mem_get_info()
            if free<2500*1024**2:
                raise RuntimeError("GPU free memory below reviewed2500MiBreserve; resource blocker")
            torch.cuda.reset_peak_memory_stats()
        meta["stage"]="train_only_transform"
        state=predictor.fit_transform(train,config);limit.check()
        assert state["fitted_families"]==sorted({r["family_id"] for r in train})
        if set(state["fitted_families"])&{r["family_id"] for r in val}:
            raise ValueError("Leakage in fitted transform")
        values,clips=predictor.transformed(train+val,state)
        model,optimizer=predictor.init_model(config,state,device,seed)
        meta.update(transform=predictor.serial_state(state),parameters=sum(p.numel() for p in model.parameters()))
        rng=random.Random(seed);checkpoints=set(checkpoints or [config["epochs"]])
        for epoch in range(1,config["epochs"]+1):
            meta.update(stage="train_epoch",epoch=epoch)
            save(CACHE/"attempts"/(attempt_id+".json"),meta)
            loss=predictor.train_epoch(model,optimizer,train,values,device,rng,limit);limit.check()
            entry=dict(epoch=epoch,train_family_weighted_case_loss=loss)
            history.append(entry)
            if epoch in checkpoints and val:
                meta["stage"]="inner_checkpoint_prediction"
                p=predictor.predict(model,val,values,device,limit);limit.check()
                entry["validation_family_logloss"]=predictor.family_loss(val,p)
                entry["validation_family_metrics"]=predictor.metrics(*predictor.family_points(val,p)[1:])
                save(CACHE/"inner-predictions"/f"{attempt_id}-epoch{epoch}.json",
                     dict(attempt_id=attempt_id,epoch=epoch,validation_families=meta["validation_families"],
                          cases=[dict(case_id=r["case_id"],family_id=r["family_id"],label=int(r["historical_robust"]=="True"),probability=float(score)) for r,score in zip(val,p)]))
                snapshots[epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            meta.update(seconds=time.monotonic()-started,clipped_coordinates_by_case=clips)
            save(CACHE/"attempts"/(attempt_id+".json"),meta)
        meta.update(stage="finished",seconds=time.monotonic()-started,
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
        limit.check()
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        temporary=checkpoint.with_suffix(".pt.tmp")
        torch.save(dict(attempt_id=attempt_id,fit_receipt=receipt,state=state,
                        model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                        snapshots=snapshots),temporary)
        temporary.replace(checkpoint)
        meta["checkpoint_sha256"]=digest(checkpoint)
    print(json.dumps(dict(attempt=attempt_id,seconds=round(meta["seconds"],2),epochs=config["epochs"])),flush=True)
    return model,state,history,snapshots,meta


def evaluate_outer(model,state,test,device,limit,name,fold,seed,oof):
    values,clips=predictor.transformed(test,state)
    p=predictor.predict(model,test,values,device,limit)
    for r,score in zip(test,p):
        oof.append(dict(model=name,seed=seed,fold=fold,unit="case",case_id=r["case_id"],family_id=r["family_id"],
                        label=int(r["historical_robust"]=="True"),probability=float(score)))
    ids,y,means=predictor.family_points(test,p)
    for f,label,score in zip(ids,y,means):
        oof.append(dict(model=name,seed=seed,fold=fold,unit="family",family_id=f,label=int(label),probability=float(score)))
    save(CACHE/"outer-clipping"/f"fold{fold}-{name}-seed{seed}.json",clips)
    return dict(family=predictor.metrics(y,means),case=predictor.metrics(np.array([int(r["historical_robust"]=="True") for r in test]),p),
                test_clipped_coordinate_count=sum(clips.values()))


def screening(train,limit,fold):
    # Fast exhaustive pairs/triples uses only label-blind case summaries + innertrain labels.
    candidates=list(itertools.combinations(range(13),2))+list(itertools.combinations(range(13),3))
    splits=inner_folds(train,3);scores=[]
    for channels in candidates:
        losses=[];meta=dict(attempt_id=f"outer{fold}-screen-"+"_".join(map(str,channels)),channels=list(channels),stage="candidate_start",history=[])
        screenpath=CACHE/"screening-attempts"/(meta["attempt_id"]+".json")
        if screenpath.exists():
            prior=read(screenpath)
            if prior.get("channels")!=list(channels):
                raise ValueError("Screening resume channel mismatch")
            if prior.get("status")=="completed":
                losses=[item["family_logloss"] for item in prior["history"]]
                if len(losses)!=3:
                    raise ValueError("Completed screening has incomplete inner folds")
                scores.append(dict(channels=list(channels),mean_logloss=float(np.mean(losses)),fold_logloss=losses))
                continue
            if prior.get("status")=="failed":
                raise RuntimeError("Failed screening requires diagnosis")
            # Keep the old record; recompute only the interrupted cheap candidate.
            number=1
            while (CACHE/"screening-attempts"/f"{meta['attempt_id']}-restart{number}.json").exists():
                number+=1
            meta["attempt_id"]+=f"-restart{number}"
        with attempt_scope(meta,CACHE/"screening-attempts"/(meta["attempt_id"]+".json"),append=False):
            for inner,a,b in splits:
                limit.check();meta.update(stage="tabular_inner_fit",inner_fold=inner,
                    current_train_families=sorted({r["family_id"] for r in a}),current_validation_families=sorted({r["family_id"] for r in b}))
                p=predictor.fit_tabular(a,b,channels=list(channels));limit.check()
                losses.append(predictor.family_loss(b,p))
                meta["history"].append(dict(inner_fold=inner,family_logloss=losses[-1],
                    train_families=sorted({r["family_id"] for r in a}),validation_families=sorted({r["family_id"] for r in b}),
                    cases=[dict(case_id=r["case_id"],family_id=r["family_id"],label=int(r["historical_robust"]=="True"),probability=float(score)) for r,score in zip(b,p)]))
                save(CACHE/"screening-attempts"/(meta["attempt_id"]+".json"),meta)
            scores.append(dict(channels=list(channels),mean_logloss=float(np.mean(losses)),fold_logloss=losses))
            meta.update(stage="finished",mean_logloss=float(np.mean(losses)))
    save(CACHE/f"screening-outer{fold}.json",dict(fold=fold,inner_folds=[dict(index=i,train=sorted({r['family_id'] for r in a}),validation=sorted({r['family_id'] for r in b})) for i,a,b in splits],candidates=scores))
    return [sorted([x for x in scores if len(x["channels"])==n],key=lambda x:(x["mean_logloss"],x["channels"]))[:2] for n in (2,3)]


def nested_search(train,device,limit,fold):
    candidates=[dict(name="nested",mode="learned",compression=32,hidden=h,lr=lr,epochs=1) for h in (8,16,32) for lr in (.0003,.001,.003)]
    stages=[]
    for k,keep,max_epochs,checkpoints in ((2,2,1,(1,)),(3,1,2,(1,2)),(5,1,4,(1,2,4))):
        ranked=[]
        for ci,config in enumerate(candidates):
            config={**config,"epochs":max_epochs}
            by_epoch=defaultdict(list)
            for ii,a,b in inner_folds(train,k):
                model,state,history,_,_=fit(a,b,config,device,42,limit,f"outer{fold}-nested-k{k}-h{config['hidden']}-lr{config['lr']}-inner{ii}",checkpoints)
                for item in history:
                    if "validation_family_logloss" in item:
                        by_epoch[item["epoch"]].append(item["validation_family_logloss"])
                del model,state;gc.collect()
            epoch=min(by_epoch,key=lambda e:(np.mean(by_epoch[e]),e))
            ranked.append(dict(config={**config,"epochs":epoch},mean_logloss=float(np.mean(by_epoch[epoch])),
                               checkpoint_logloss={str(e):dict(mean=float(np.mean(v)),values=v) for e,v in by_epoch.items()}))
        ranked.sort(key=lambda x:(x["mean_logloss"],x["config"]["hidden"],x["config"]["lr"],x["config"]["epochs"]))
        stages.append(dict(k=k,max_epochs=max_epochs,checkpoints=list(checkpoints),ranked=ranked))
        # Each stage starts a fresh trajectory; budgets1/2/4 apply equally to its surviving candidates.
        candidates=[x["config"] for x in ranked[:keep]]
    selected=stages[-1]["ranked"][0]["config"]
    save(CACHE/f"nested-outer{fold}.json",dict(stages=stages,selected=selected))
    return selected,stages


def bootstrap_summary(oof,limit):
    names=sorted({r["model"] for r in oof});summary={}
    total_groups=len({(r["model"],r["seed"]) for r in oof});groups_done=0
    for name in names:
        limit.check()
        seeds=sorted({r["seed"] for r in oof if r["model"]==name})
        for seed in seeds:
            limit.check()
            family=sorted([r for r in oof if r["model"]==name and r["seed"]==seed and r["unit"]=="family"],key=lambda r:r["family_id"])
            if len(family)!=72 or len({r["family_id"] for r in family})!=72:
                raise ValueError("Incomplete or duplicate family OOF")
            y=np.array([r["label"] for r in family]);p=np.array([r["probability"] for r in family])
            key=name+f"_seed{seed}";observed=predictor.metrics(y,p)
            references={}
            for baseline in ("baseline_length","baseline_geometry"):
                base=sorted([r for r in oof if r["model"]==baseline and r["seed"]==42 and r["unit"]=="family"],key=lambda r:r["family_id"])
                if [r["family_id"] for r in base]!=[r["family_id"] for r in family] or [r["label"] for r in base]!=[r["label"] for r in family]:
                    raise ValueError("Paired baseline membership mismatch")
                references[baseline]=np.array([r["probability"] for r in base])
            rng=np.random.default_rng(93042);draws=defaultdict(list);paired=defaultdict(lambda:defaultdict(list))
            # Allocate remaining bootstrap time across all unprocessed arms; reserve60s for finalization.
            allowance=max(0,(limit.remaining()-60)/(total_groups-groups_done));bootstrap_started=time.monotonic();repeats=0
            for _ in range(2000):
                limit.check()
                if time.monotonic()-bootstrap_started>=allowance:
                    break
                ids=np.concatenate([rng.choice(np.flatnonzero(y==label),36,replace=True) for label in (0,1)])
                sampled=predictor.metrics(y[ids],p[ids])
                for metric,value in sampled.items():
                    draws[metric].append(value)
                for baseline,score in references.items():
                    baseline_metrics=predictor.metrics(y[ids],score[ids])
                    for metric in ("AUROC","logloss"):
                        paired[baseline][metric].append(sampled[metric]-baseline_metrics[metric])
                repeats+=1
            summary[key]=dict(pooled_family=observed,bootstrap_repeats=repeats,bootstrap_target_repeats=2000,
                              bootstrap_target_complete=repeats==2000,conditional_family_bootstrap95={m:np.quantile(v,[.025,.975]).tolist() for m,v in draws.items()},
                              paired_delta_bootstrap95={b:{m:np.quantile(v,[.025,.975]).tolist() for m,v in ms.items()} for b,ms in paired.items()},
                              bootstrap_precision_limitation="Conditional Monte Carlo intervals;actual repeats shown, truncated sampling yields lower precision")
            groups_done+=1;limit.check();save(CACHE/"partial-summary.json",summary)
    return summary


def save_oof(oof):
    path=CACHE/"oof.jsonl"
    keys=[(r["model"],r["seed"],r["fold"],r["unit"],r.get("case_id",r["family_id"])) for r in oof]
    if len(keys)!=len(set(keys)):
        raise ValueError("Duplicate OOF identity")
    old=path.read_text(encoding="utf-8") if path.exists() else ""
    prior=[json.loads(line) for line in old.splitlines()]
    if oof[:len(prior)]!=prior:
        raise ValueError("Refuse to overwrite or remove prior OOF")
    temp=path.with_suffix(".jsonl.tmp")
    temp.write_text(old+"".join(json.dumps(r,allow_nan=False)+"\n" for r in oof[len(prior):]),encoding="utf-8")
    temp.replace(path)


def persist_progress(oof,folds,current,started):
    save_oof(oof)
    save(CACHE/"fold-progress.json",dict(completed=folds,current=current))
    save(STUDY/"result.json",dict(status="running",complete=False,protocol=PROTOCOL,code_hashes=code_hashes(),
          complete_outer_folds=len(folds),current_outer_fold=current["fold"],
          current_completed_arms=sorted(current["arms"]),folds=folds,partial_current_fold=current,
          wall_seconds=time.monotonic()-started,private_oof_path=str(CACHE/"oof.jsonl")))


def load_resume(frozen):
    progress=read(CACHE/"fold-progress.json")
    oof=[json.loads(line) for line in (CACHE/"oof.jsonl").read_text(encoding="utf-8").splitlines()]
    folds=progress["completed"];current=progress.get("current")
    records=folds+([current] if current is not None else [])
    if [r["fold"] for r in folds]!=list(range(1,len(folds)+1)):
        raise ValueError("Resume completed outer folds are not a contiguous prefix")
    if current is not None and current["fold"]!=len(folds)+1:
        raise ValueError("Resume current fold is not the next fold")
    expected_keys=set()
    for record in records:
        split=next(s for s in frozen["folds"] if s["fold"]==record["fold"])
        test=rows_for(frozen["rows"],split["test"])
        for name,metrics in record["arms"].items():
            seed=42;model=name
            if name.startswith("nested_learned32_seed"):
                seed=int(name.removeprefix("nested_learned32_seed"));model="nested_learned32"
            cases=[r for r in oof if r["fold"]==record["fold"] and r["model"]==model and r["seed"]==seed and r["unit"]=="case"]
            families=[r for r in oof if r["fold"]==record["fold"] and r["model"]==model and r["seed"]==seed and r["unit"]=="family"]
            if len(cases)!=len(test) or {r["case_id"] for r in cases}!={r["case_id"] for r in test}:
                raise ValueError("Resume OOF case coverage mismatch")
            by_id={r["case_id"]:r for r in cases}
            for row in test:
                item=by_id[row["case_id"]]
                if item["family_id"]!=row["family_id"] or item["label"]!=int(row["historical_robust"]=="True"):
                    raise ValueError("Resume OOF label/family mismatch")
            scores=[by_id[r["case_id"]]["probability"] for r in test]
            ids,y,p=predictor.family_points(test,scores)
            family_by_id={r["family_id"]:r for r in families}
            if len(families)!=len(ids) or set(family_by_id)!=set(ids):
                raise ValueError("Resume OOF family coverage mismatch")
            for family,label,probability in zip(ids,y,p):
                item=family_by_id[family]
                if item["label"]!=int(label) or not np.isclose(item["probability"],probability,rtol=0,atol=1e-12):
                    raise ValueError("Resume family averaging mismatch")
            actual=predictor.metrics(y,p)
            if any(not np.isclose(actual[k],metrics["family"][k],rtol=0,atol=1e-12) for k in actual):
                raise ValueError("Resume recorded metric mismatch")
            if name in {c["name"] for c in fixed_arms()}:
                config=next(c for c in fixed_arms() if c["name"]==name)
                _,meta,completed=find_fit(f"outer{record['fold']}-{name}",fit_receipt(rows_for(frozen["rows"],split["train"]),rows_for(frozen["rows"],split["validation"]),config,42,None))
                if not completed or len(meta["history"])!=config["epochs"]:
                    raise ValueError("Resume arm not backed by completed fit")
            expected_keys.update((model,seed,record["fold"],"case",r["case_id"]) for r in test)
            expected_keys.update((model,seed,record["fold"],"family",f) for f in ids)
    keys=[(r["model"],r["seed"],r["fold"],r["unit"],r.get("case_id",r["family_id"])) for r in oof]
    if len(keys)!=len(set(keys)) or set(keys)!=expected_keys:
        raise ValueError("Resume OOF duplicates/orphan entries: stop for recovery")
    return oof,folds,current


def first_fold_review_approved(oof):
    path=CACHE/"first-fold-review-approval.json"
    if not path.exists():
        return False
    packetpath=CACHE/"first-fold-review-packet.json"
    approval=read(path);packet=read(packetpath)
    first=[r for r in oof if r["fold"]==1]
    identity=__import__("hashlib").sha256(json.dumps(first,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if packet.get("code_hashes")!=code_hashes():
        runtime_approval=require_runtime_job_approval()
        if approval.get("windows_job_runtime_packet_sha256")!=runtime_approval["packet_sha256"]:
            raise ValueError("First-fold continuation approval lacks current runtime job binding")
    if (approval.get("packet_sha256")!=digest(packetpath)
        or packet.get("input_sha256")!=digest(CACHE/"input-freeze.json") or packet.get("first_fold_oof_sha256")!=identity):
        raise ValueError("First-fold checkpoint review approval identity mismatch")
    return True


def resource_forecast(frozen,folds,current):
    """Label/score-blind work estimate; retains worst measured pilot and explicit setup costs."""
    pilot=read(CACHE/"runtime-pilot.json")
    ref=rows_for(frozen["rows"],frozen["folds"][0]["train"])
    token_meta={r["case_id"]:read(features.case_path(r["case_id"],"meta.json")) for r in frozen["rows"]}
    def tokens(rows,stream="generated"):
        metas=[token_meta[r["case_id"]] for r in rows]
        key="prompt_tokens" if stream=="prompt" else "generated_tokens"
        return sum(m[key]+(m["prompt_tokens"] if stream=="prompt_generated" else 0) for m in metas)
    reference_tokens=tokens(ref)
    unit_seconds=max(pilot["seconds"])/reference_tokens
    observed_rates=[]
    for path in (CACHE/"attempts").glob("*.json"):
        meta=read(path)
        if meta.get("status")!="completed":
            continue
        train_rows=rows_for(frozen["rows"],meta["train_families"])
        workload=tokens(train_rows)*meta["config"]["epochs"]
        observed_rates.append(dict(attempt_id=meta["attempt_id"],seconds_per_training_token=meta["seconds"]/max(workload,1)))
    # Count all measured fit time, including transforms/checkpoint inference, as training.
    # Thus new slow fits can only raise the estimate; never silently lower its pilot baseline.
    unit_seconds=max([unit_seconds]+[r["seconds_per_training_token"] for r in observed_rates])
    tasks=[]
    for split in frozen["folds"]:
        fold=split["fold"]
        if any(r["fold"]==fold for r in folds):
            continue
        done=current["arms"] if current is not None and current["fold"]==fold else {}
        train,val,test=(rows_for(frozen["rows"],split[key]) for key in ("train","validation","test"))
        for config in fixed_arms():
            if config["name"] not in done:
                stream=config.get("stream","generated")
                tasks.append(dict(id=f"outer{fold}-{config['name']}",train_tokens=tokens(train,stream),epochs=3,
                                  prediction_tokens=tokens(val,stream)+tokens(test,stream)))
        for size in (2,3):
            if f"selected_{size}channels" not in done:
                for candidate in range(2):
                    tasks.append(dict(id=f"outer{fold}-combo{size}-candidate{candidate}",train_tokens=tokens(train),epochs=3,
                                      prediction_tokens=tokens(val)+tokens(test)/2))
        if "nested_learned32_seed42" not in done:
            for k,candidates,epochs,checks in ((2,9,1,1),(3,2,2,2),(5,1,4,3)):
                for ii,a,b in inner_folds(train,k):
                    for candidate in range(candidates):
                        tasks.append(dict(id=f"outer{fold}-nested-k{k}-inner{ii}-candidate{candidate}",train_tokens=tokens(a),epochs=epochs,
                                          prediction_tokens=tokens(b)*checks))
            tasks.append(dict(id=f"outer{fold}-nested-seed42",train_tokens=tokens(train),epochs=4,
                              prediction_tokens=tokens(val)+tokens(test)))
    # Predictor forward measured separately is not available: charge a full training-token rate.
    weighted_seconds=sum((t["train_tokens"]*t["epochs"]+t["prediction_tokens"])*unit_seconds for t in tasks)
    setup_seconds=len(tasks)*2.0
    forecast=(weighted_seconds+setup_seconds)*1.15+1500
    return dict(tasks=tasks,reference_fulltrain_tokens=reference_tokens,worst_measured_epoch_seconds=max(pilot["seconds"]),
                seconds_per_training_token=unit_seconds,actual_fit_rate_receipts=observed_rates,
                token_weighted_train_and_prediction_seconds=weighted_seconds,per_fit_setup_allowance_seconds=2.,
                setup_allowance_seconds=setup_seconds,CPU_screening_aggregation_allowance_seconds=1500,
                safety_multiplier=1.15,forecast_seconds=forecast,required_spare_seconds=1800,
                heuristic_not_upper_bound=True,seed_panel_removed=[142,242],
                assumption="Training/prediction cost proportional to full tokens at worst measured pilot rate; extra2s/fitsetup; prediction charged as training; CPU1500s;15%inflation;30minrequiredspare")


def run(device,resume=False):
    require_review()
    deadline=os.environ.get("AIMO_GEOMETRY_DEADLINE")
    if deadline is None:
        raise RuntimeError("Use geometry_gru_support --supervise:external24hdeadline is mandatory")
    limit=Limit(24,deadline=float(deadline))
    # Gate already verified an existing freeze:never recreate membership in an approved run.
    frozen=read(CACHE/"input-freeze.json");oof=[];fold_records=[];current=None
    if resume:
        oof,fold_records,current=load_resume(frozen)
        if len(fold_records)>=1 and not first_fold_review_approved(oof):
            raise RuntimeError("First outerfold completed: fresh independent checkpoint review required before continuation")
    status="running";started=time.monotonic()
    if not resume:
        save(STUDY/"result.json",dict(status=status,protocol=PROTOCOL,code_hashes=code_hashes()))
    try:
        for i,row in enumerate(frozen["rows"],1):
            limit.check();features.extract(row);limit.check()
            if i%20==0:
                print(json.dumps(dict(extraction=i,total=426)),flush=True)
        first=frozen["folds"][0];train=rows_for(frozen["rows"],first["train"])
        previous=read(ROOT/".runtime/geometry-gru-study-v1/runtime-pilot.json")
        config=dict(name="runtime_pilot_h32",mode="learned",compression=32,hidden=32,lr=.001,epochs=1)
        if not resume:
            model,state,history,_,meta=fit(train,[],config,device,42,limit,"pilot-learned32-hidden32")
            pilots=previous["seconds"]+[meta["seconds"]];del model,state;gc.collect()
            forecast=max(pilots)*1520*1.15+1500
            save(CACHE/"runtime-pilot.json",dict(seconds=pilots,reused_v1_pilots=2,new_v2_pilots=1,
                  conservative_remaining_seconds=forecast,remaining_actual_seconds=limit.remaining(),
                  heuristic_not_upper_bound=True,safety_multiplier=1.15,CPU_aggregation_allowance_seconds=1500))
        else:
            _,pilot_meta,completed=find_fit("pilot-learned32-hidden32",fit_receipt(train,[],config,42,None))
            if not completed or len(pilot_meta["history"])!=1:
                raise ValueError("Completed runtime pilot receipt invalid")
            estimate=resource_forecast(frozen,fold_records,current)
            save(CACHE/"resume-resource-forecast.json",dict(estimate,remaining_actual_seconds=limit.remaining(),observed_unix=time.time()))
            forecast=estimate["forecast_seconds"]+estimate["required_spare_seconds"]
        if forecast>limit.remaining():
            raise RuntimeError("v2runtimeforecast exceeds remainingoriginal24hdeadline; stop for root decision beforemorefits")
        for split in frozen["folds"]:
            fold=split["fold"]
            if any(r["fold"]==fold for r in fold_records):
                continue
            train,val,test=(rows_for(frozen["rows"],split[key]) for key in ("train","validation","test"))
            record=current if current is not None and current["fold"]==fold else dict(fold=fold,arms={},selection={})
            # Public baselines use exactlysame rows and immutablefamilyfolds.
            for kind in ("length","geometry"):
                if "baseline_"+kind in record["arms"]:
                    continue
                limit.check();p=predictor.fit_tabular(train,test,kind=kind);limit.check()
                name="baseline_"+kind
                for r,score in zip(test,p):
                    oof.append(dict(model=name,seed=42,fold=fold,unit="case",case_id=r["case_id"],family_id=r["family_id"],label=int(r["historical_robust"]=="True"),probability=float(score)))
                ids,y,means=predictor.family_points(test,p)
                for f,label,score in zip(ids,y,means):
                    oof.append(dict(model=name,seed=42,fold=fold,unit="family",family_id=f,label=int(label),probability=float(score)))
                record["arms"][name]=dict(family=predictor.metrics(y,means))
                limit.check();persist_progress(oof,fold_records,record,started)
            for config in fixed_arms():
                if config["name"] in record["arms"]:
                    continue
                model,state,_,_,_=fit(train,val,config,device,42,limit,f"outer{fold}-"+config["name"])
                record["arms"][config["name"]]=evaluate_outer(model,state,test,device,limit,config["name"],fold,42,oof)
                limit.check();persist_progress(oof,fold_records,record,started)
                del model,state;gc.collect()
            for size,candidates in zip((2,3),screening(train,limit,fold)):
                if f"selected_{size}channels" in record["arms"]:
                    continue
                ranked=[]
                for candidate in candidates:
                    channels=candidate["channels"]
                    config=dict(name=f"selected_{size}channels",mode="raw",channels=channels,hidden=8,lr=.001,epochs=3)
                    model,state,history,_,_=fit(train,val,config,device,42,limit,f"outer{fold}-combo-"+"_".join(map(str,channels)))
                    ranked.append((history[-1]["validation_family_logloss"],channels,model,state,config))
                winner=min(ranked,key=lambda x:(x[0],x[1]))
                _,channels,model,state,config=winner
                record["selection"][config["name"]]=dict(channels=channels,validation_family_logloss=winner[0])
                record["arms"][config["name"]]=evaluate_outer(model,state,test,device,limit,config["name"],fold,42,oof)
                limit.check();persist_progress(oof,fold_records,record,started)
                del ranked,winner,model,state;gc.collect()
            selected,stages=nested_search(train,device,limit,fold)
            record["selection"]["nested_learned32"]=dict(config=selected,stage_k=[2,3,5],stage_logloss=[s["ranked"][0]["mean_logloss"] for s in stages])
            for seed in (42,):
                if f"nested_learned32_seed{seed}" in record["arms"]:
                    continue
                model,state,_,_,_=fit(train,val,selected,device,seed,limit,f"outer{fold}-nested-selected-seed{seed}")
                record["arms"][f"nested_learned32_seed{seed}"]=evaluate_outer(model,state,test,device,limit,"nested_learned32",fold,seed,oof)
                limit.check();persist_progress(oof,fold_records,record,started)
                torch.save(model.state_dict(),CACHE/f"outer{fold}-nested-seed{seed}.pt")
                del model,state;gc.collect()
            fold_records.append(record);save_oof(oof);save(CACHE/"fold-progress.json",dict(completed=fold_records,current=None));limit.check()
            current=None
            if len(fold_records)==1 and not first_fold_review_approved(oof):
                first=[r for r in oof if r["fold"]==1]
                save(CACHE/"first-fold-review-packet.json",dict(code_hashes=code_hashes(),input_sha256=digest(CACHE/"input-freeze.json"),
                    first_fold_oof_sha256=__import__("hashlib").sha256(json.dumps(first,sort_keys=True,allow_nan=False).encode()).hexdigest(),
                    actual_fold=record,protocol=PROTOCOL,claims="One exploratory outerfold complete; no pooled72family conclusion; secondary seeds not executed"))
                save(STUDY/"result.json",dict(status="paused_awaiting_first_fold_independent_review",complete=False,
                    protocol=PROTOCOL,code_hashes=code_hashes(),complete_outer_folds=1,folds=fold_records,
                    secondary_seed_panel_not_run=[142,242],private_oof_path=str(CACHE/"oof.jsonl")))
                print(json.dumps(dict(status="paused_awaiting_first_fold_independent_review",complete_outer_folds=1)),flush=True)
                return
        summary=bootstrap_summary(oof,limit)
        all_bootstraps_complete=all(s["bootstrap_target_complete"] for s in summary.values())
        status="completed_awaiting_independent_postreview" if all_bootstraps_complete else "model_fits_complete_bootstrap_partial_awaiting_postreview"
        matched=[]
        old_ids=set(frozen["prior_417_case_ids"])
        for name,seed in sorted({(r["model"],r["seed"]) for r in oof}):
            limit.check()
            cases=[r for r in oof if r["model"]==name and r["seed"]==seed and r["unit"]=="case" and r["case_id"] in old_ids]
            if len(cases)!=417:
                raise ValueError("Matched417OOF incomplete")
            grouped=defaultdict(list)
            for r in cases:
                grouped[r["family_id"]].append(r)
            y=np.array([grouped[f][0]["label"] for f in sorted(grouped)])
            p=np.array([np.mean([r["probability"] for r in grouped[f]]) for f in sorted(grouped)])
            matched.append(dict(model=name,seed=seed,cases=417,families=len(grouped),pooled_family=predictor.metrics(y,p)))
        fold_mean={name:{m:float(np.mean([r["arms"][name]["family"][m] for r in fold_records])) for m in ("AUROC","logloss")} for name in fold_records[0]["arms"]}
        limit.check()
        save(STUDY/"result.json",dict(status=status,protocol=PROTOCOL,data=dict(cases=426,families=72,snapshot_sha256=digest(CACHE/"input-freeze.json")),
                 code_hashes=code_hashes(),folds=fold_records,summary=summary,mean_fold_family=fold_mean,matched417_subset=matched,wall_seconds=time.monotonic()-started,
                 complete=all_bootstraps_complete,model_fit_coverage_complete=True,bootstrap_coverage_complete=all_bootstraps_complete,
                 private_oof_path=str(CACHE/"oof.jsonl"),private_attempts_path=str(CACHE/"attempts.jsonl")))
        report(fold_records,summary,status);limit.check()
    except Exception as exc:
        save_oof(oof)
        status="stopped_"+type(exc).__name__
        log_attempt(dict(status=status,error=str(exc),wall_seconds=time.monotonic()-started))
        partial=read(STUDY/"result.json") if (STUDY/"result.json").exists() else {}
        partial.update(status=status,complete=False,error=str(exc),protocol=PROTOCOL,code_hashes=code_hashes(),
                       complete_outer_folds=len(fold_records),wall_seconds=time.monotonic()-started,folds=fold_records)
        if (CACHE/"partial-summary.json").exists():
            partial["partial_summary"]=read(CACHE/"partial-summary.json")
        save(STUDY/"result.json",partial)
        raise


def report(folds,summary,status):
    lines=["# Geometry → GRU: исследование замороженного EOS-корпуса", "",f"Статус: {status}.","",
           "426 ответов,72семейства; основной результат — pooled OOF по семействам. Семейный score: среднее вероятностей вариантов.",
           "Старые внешние folds уже просматривались: результаты являются exploratory. Независимая итоговая проверка пока не выполнена.","",
           "| Модель/seed | AUROC [conditional95% CI] | logloss | AP | Brier | balanced accuracy | bootstrap n |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name,item in summary.items():
        m=item["pooled_family"]
        ci=item["conditional_family_bootstrap95"].get("AUROC")
        ci_text=f"[{ci[0]:.4f},{ci[1]:.4f}]" if ci is not None else "не вычислен"
        lines.append(f"|{name}|{m['AUROC']:.4f} {ci_text}|{m['logloss']:.4f}|{m['AP']:.4f}|{m['Brier']:.4f}|{m['balanced_accuracy']:.4f}|{item['bootstrap_repeats']}|")
    attempts={}
    for line in (CACHE/"attempts.jsonl").read_text(encoding="utf-8").splitlines():
        item=json.loads(line)
        if "attempt_id" in item:
            attempts[item["attempt_id"]]=item
    attempt_lines=["# Все GPU попытки", "", "В таблице последняя запись каждого ID. Private .runtime хранит checkpoints,предсказания и точные family IDs.","",
                   "| ID | status/stage | mode/stream | channels | compression | hidden | lr | epochs | seed | seconds | inner family logloss |",
                   "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for aid,item in attempts.items():
        config=item.get("config",{});history=item.get("history",[])
        loss=history[-1].get("validation_family_logloss") if history else None
        attempt_lines.append(f"|{aid}|{item.get('status')}/{item.get('stage')}|{config.get('mode')}/{config.get('stream','generated')}|{config.get('channels','all')}|{config.get('compression','—')}|{config.get('hidden')}|{config.get('lr')}|{config.get('epochs')}|{item.get('seed')}|{item.get('seconds',0):.2f}|{loss if loss is not None else '—'}|")
    (STUDY/"ATTEMPTS_RU.md").write_text("\n".join(attempt_lines)+"\n",encoding="utf-8")
    import csv
    with (STUDY/"SCREENING.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=("outer_fold","channels","mean_inner_family_logloss","inner_fold1","inner_fold2","inner_fold3"));writer.writeheader()
        for fold in range(1,11):
            path=CACHE/f"screening-outer{fold}.json"
            if path.exists():
                for candidate in read(path)["candidates"]:
                    writer.writerow(dict(outer_fold=fold,channels="+".join(CHANNELS[c] for c in candidate["channels"]),
                                         mean_inner_family_logloss=candidate["mean_logloss"],
                                         **{f"inner_fold{i}":value for i,value in enumerate(candidate["fold_logloss"],1)}))
    logical_ids={aid.split("-restart")[0] for aid in attempts}
    lines.extend(["",f"Покрытие: {len(logical_ids)}/541 logical GPU trajectories; {len(attempts)} actual starts including preserved interrupted attempt; {len(folds)}/10 внешних folds завершены. Два прежних runtime pilots сохранены отдельно; original24hdeadline не продлён. Exact bootstrap n указан по модели.",
                  "Secondary seeds142/242 и prompt-only/prompt+generated/output3GRU/learned8/PCA16/L1max64 controls сняты перед resume только по бюджету. Их результатов и устойчивости по seed этот опыт не оценивает.",
                  "Все фактические GPU попытки — ATTEMPTS_RU.md. Все дешёвые pair/triple screening candidates — SCREENING.csv.",
                  "Пары и тройки выбирались отдельно внутри каждого outer fold; глобальный лучший канал на просмотренных test scores не объявляется подтверждённой находкой."])
    lines.extend(["","## Метод и ограничения","", "Все токены и36блоков сохранены; нет Q/content/service masks, обрезания, временного усреднения или TBPTT.",
                  "sign(x)log1p(abs(x)) → train-only mean/std → явный clip[-20,20] → опциональное сжатие → полный GRU → последний h.",
                  "PCA и L1 оцениваются только внутри train каждой проверки. Case-loss коэффициенты обратно числу вариантов семьи суммируются одинаково по семьям; Adam и gradient clipping не гарантируют одинаковое влияние семей на обновления.",
                  "13 каналов содержат алгебраическую избыточность: a_plus_m2=a2+m2+2am; h_minus_r2=h2+r2-2rh. Реальные u/h сохраняют округление модели.",
                  "78пар и286троек сначала проверялись дешёвым tabular-предиктором внутри innertrain; полный GRU проверял только2лучших каждого размера.",
                  "Nested поиск шёл k=2→3→5 с9→2→1гиперпараметрами и эпохами1→2→4; ранний отсев может исключать медленно обучающиеся настройки.Это сравнение стадий поиска, не чистый причинный эффект k.",
                  "Внешний test не использовался для выбора. Более32/64координат сами по себе не гарантируют лучшую обобщающую способность.",
                  "Bootstrap условен на корпусе и обученных моделях, не включает всю неопределённость обучения. Actual repeats каждого arm записаны в result.json;sampling≤2000 ограничен общим дедлайном.72семейства и мало inner validation ограничивают точность.",
                  "Прогноз robust доступен после полной генерации вместе с EOS. L1 без выбранных координат остаётся recurrent control и может отражать длину sequence.",
                  "Связь признаков с исторической меткой не доказывает причинность. EOS-only и неоднородные версии collection создают selection/provenance ограничения.",
                  "","## Воспроизводимость","", "Настройки, кодовые SHA и все агрегаты — result.json. Private .runtime содержит frozen membership,foldIDs,все попытки,OOF и модели.",
                  "Обучение запускалось только после независимого prereview; для принятия результата требуется новый независимый postreview."])
    (STUDY/"REPORT_RU.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def execution_checks():
    """Actual synthetic failure/deadline/mutation paths; no real predictor fitting."""
    import tempfile
    import subprocess
    import sys
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix="aimo-geometry-check-") as directory:
        directory=Path(directory);path=directory/"attempt.json"
        meta=dict(attempt_id="synthetic_failure",stage="epoch2",epoch=2,history=[dict(epoch=1,loss=.5)])
        try:
            with attempt_scope(meta,path,append=False):
                raise RuntimeError("synthetic execution failure")
        except RuntimeError:
            pass
        actual=read(path)
        assert actual["status"]=="failed" and actual["epoch"]==2 and actual["history"]==[dict(epoch=1,loss=.5)]
        freeze_path=directory/"freeze.json";save(freeze_path,dict(members=[1,2]))
        frozen_sha=digest(freeze_path);verify_snapshot(freeze_path,frozen_sha)
        save(freeze_path,dict(members=[1,3]))
        try:
            verify_snapshot(freeze_path,frozen_sha)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Modified snapshot was accepted")
        for limit in (Limit(hours=0),Limit(24,deadline=time.time()-1)):
            try:
                limit.check()
            except TimeoutError:
                pass
            else:
                raise AssertionError("Expired cooperative deadline accepted")
        # Bootstrap must reject an expired limit before calculating even synthetic metrics.
        try:
            bootstrap_summary([dict(model="dummy",seed=42)],Limit(hours=0))
        except TimeoutError:
            pass
        else:
            raise AssertionError("Aggregation ignored deadline")
        process=subprocess.Popen([sys.executable,"-c","import time; time.sleep(10)"],
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        stopped=wait_to_deadline(process,time.time()+.05)
        assert stopped["status"]=="hard_timeout" and process.poll() is not None
        result_path=directory/"result.json";save(result_path,dict(status="running",partial_summary={"armA":.5}))
        partial=preserve_timeout_partial(result_path)
        assert partial["complete"] is False and partial["partial_summary"]=={"armA":.5}
        interrupted_path=directory/"attempts"/"interrupted.json"
        save(interrupted_path,dict(status="started",epoch=2,stage="train_epoch",history=[dict(epoch=1)]))
        mark_interrupted_attempts(directory)
        interrupted=read(interrupted_path)
        assert interrupted["status"]=="interrupted_external_deadline" and interrupted["history"]==[dict(epoch=1)]
    return dict(failed_attempt_retains_stage_and_history=True,mutated_snapshot_rejected=True,
                cooperative_deadline_enforced=True,aggregation_deadline_enforced=True,
                external_process_deadline_kills=True,timeout_preserves_partial_result=True,external_timeout_marks_active_attempt=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("checkpoint","synthetic-checks","run"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.command=="synthetic-checks":
        print(json.dumps(dict(features=features.synthetic_checks(),predictor=predictor.synthetic_checks(),execution=execution_checks())))
    elif args.command=="checkpoint":
        predictor_checks=predictor.synthetic_checks()
        PROTOCOL["predictor_synthetic_checks"]=predictor_checks
        PROTOCOL["execution_synthetic_checks"]=execution_checks()
        PROTOCOL["prerun_review_resolution"]="M1global+externaldeadline,M2start/failure+cheapcandidateprogress,M3launchsnapshotSHA fixed; privateinnercheckpointpredictions retained; no scientificmethodchange"
        packet=features.checkpoint(PROTOCOL)
        print(json.dumps(dict(packet=str(CACHE/"neutral-pre-review-packet.json"),status=packet["status"])))
    else:
        if args.device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no silent CPU fallback")
        torch.set_num_threads(8)
        run(args.device,args.resume)


if __name__=="__main__":
    main()
