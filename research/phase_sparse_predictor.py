"""Per-view BCE, shared trainable projection/GRU, pooled case/family metrics."""
from __future__ import annotations
from collections import Counter
import copy
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence
from sklearn.metrics import accuracy_score,balanced_accuracy_score,log_loss,roc_auc_score,brier_score_loss
from research.phase_sparse_features import Scale,views,paths_for
from research.phase_sparse__support import CACHE,save

MAX_EPOCHS=48
PATIENCE=8
MICRO_VIEWS=4
ACCUMULATE_CASES=8

class Head(nn.Module):
    def __init__(self,width,config):
        super().__init__(); self.historical=config['source']=='phase_q_historical'
        projected=config['projection']
        self.project=nn.Sequential(nn.Linear(width,projected),nn.GELU()) if projected else nn.Identity()
        self.gru=nn.GRU(projected or width,config['hidden'],batch_first=True)
        self.linear=(nn.Sequential(nn.Linear(config['hidden']+8,16),nn.GELU(),nn.Dropout(.1),nn.Linear(16,1))
            if self.historical else nn.Linear(config['hidden']+8,1))
    def forward(self,arrays,covariates):
        # pack_sequence excludes all padding from projection/scaling/GRU aggregation.
        packed=pack_sequence([self.project(x) for x in arrays],enforce_sorted=False)
        _,h=self.gru(packed)
        return self.linear(torch.cat((h[-1],covariates),dim=1)).flatten()

def scores(rows,probabilities):
    if len(rows)!=len(probabilities): raise ValueError('Probability/case count mismatch')
    if not len(rows) or len({r['case_id'] for r in rows})!=len(rows): raise ValueError('Empty/duplicate case population')
    groups={};labels={}
    for r,p in zip(rows,probabilities):
        groups.setdefault(r['family_id'],[]).append(float(p));y=int(r['historical_robust']=='True')
        if r['family_id'] in labels and labels[r['family_id']]!=y: raise ValueError('Family label mismatch')
        labels[r['family_id']]=y
    ids=sorted(groups);y=np.array([labels[f] for f in ids]);p=np.array([np.mean(groups[f]) for f in ids])
    if not np.isfinite(p).all(): raise ValueError('Nonfinite family probability')
    metrics=dict(accuracy=float(accuracy_score(y,p>=.5)),balanced_accuracy=float(balanced_accuracy_score(y,p>=.5)),
        logloss=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])),
        AUROC=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
        Brier=float(brier_score_loss(y,p)),families=len(ids),threshold=.5)
    return metrics,ids,y,p

def mass_for(rows):
    counts=Counter(r['family_id'] for r in rows)
    return {r['case_id']:1/len(counts)/counts[r['family_id']] for r in rows}

@torch.no_grad()
def predict(model,scale,rows,config,device,guard):
    guard.require_protected()
    model.eval();result=[]
    for r in rows:
        guard.check(paths_for(r,config));x,indices,c=views(r,config);value=0.
        for start in range(0,len(indices),MICRO_VIEWS):
            ix=indices[start:start+MICRO_VIEWS]
            guard.allocation(device,sum(len(a) for a in ix)*(x.shape[1]+config['projection']+config['hidden'])*4*24+128*1024**2)
            arrays=[torch.from_numpy(scale.transform(x[a])).to(device) for a in ix]
            cov=torch.from_numpy(np.stack([scale.covariates(c)]*len(ix))).to(device)
            p=torch.sigmoid(model(arrays,cov)).cpu().numpy()
            value+=sum(float(v)*len(a)/len(x) for v,a in zip(p,ix))
        result.append(value)
    return np.array(result)

def fit(train,validation,config,device,guard,name,max_epochs=MAX_EPOCHS,fixed_epochs=None,lr_plan=None,seed=42,pilot=False):
    """Only caller's approved protected guard permits real fitting.

    Every case contributes all views once each epoch. Microbatch backward streams
    views; optimizer steps after8 complete cases (including a final partial batch).
    The same fixed multiplicative factor len(train)/8 applies to every case, so
    the final partial batch cannot silently change case/family gradient mass.
    """
    began=time.monotonic()
    if guard is None: raise RuntimeError('Protected guard required')
    guard.require_protected()
    from research.phase_sparse_experiment import validate_fit_scope,fit_admission
    validate_fit_scope(train,validation,config,name,max_epochs,fixed_epochs,lr_plan,seed,pilot,guard.protected_stage)
    fit_admission(config,len(train),fixed_epochs or max_epochs,guard,name)
    path=CACHE/'fits'/f'{name}.json'
    if path.exists(): raise RuntimeError('Fit already attempted; no replay/overwrite')
    if pilot and max_epochs!=2: raise ValueError('Timing pilot exact2epochs')
    if not pilot and max_epochs!=MAX_EPOCHS: raise ValueError('No hidden epoch budget cuts')
    if {r['family_id'] for r in train}&{r['family_id'] for r in validation}: raise ValueError('Family leakage')
    if fixed_epochs is not None and not(1<=fixed_epochs<=MAX_EPOCHS and lr_plan is not None and len(lr_plan)==fixed_epochs): raise ValueError('Own-inner refit schedule required')
    save(path,dict(status='attempt_started',name=name,config=config,seed=seed,
        train_case_ids=[r['case_id'] for r in train],validation_case_ids=[r['case_id'] for r in validation],
        max_epochs=max_epochs,fixed_epochs=fixed_epochs,pilot=pilot,history=[],
        scientific_post_review_accepted=False,fresh_POST_required=True))
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    guard.allocation(device)
    if str(device).startswith('cuda'): torch.cuda.reset_peak_memory_stats(device)
    scale=Scale().fit(train,config,guard)
    guard.allocation(device,len(scale.mean)*(config['projection'] or config['hidden'])*24+128*1024**2)
    model=Head(len(scale.mean),config).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['wd'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3,min_lr=1e-5)
    weights=mass_for(train);best_loss=float('inf');best_epoch=0;best_state=None;history=[];free_min=None
    epochs=fixed_epochs or max_epochs;stop='fixed_refit_epochs' if fixed_epochs else 'explicit_max48'
    for epoch in range(1,epochs+1):
        guard.check();model.train();order=np.random.permutation(len(train));loss_sum=0.;seen=0
        if lr_plan is not None:
            for group in optimizer.param_groups: group['lr']=lr_plan[epoch-1]
        optimizer.zero_grad(set_to_none=True)
        for ri,row_index in enumerate(order):
            r=train[int(row_index)];guard.check(paths_for(r,config));x,indices,c=views(r,config)
            for start in range(0,len(indices),MICRO_VIEWS):
                ix=indices[start:start+MICRO_VIEWS]
                estimate=sum(len(a) for a in ix)*(x.shape[1]+config['projection']+config['hidden'])*4*24+128*1024**2
                free=guard.allocation(device,estimate)
                if free is not None: free_min=free if free_min is None else min(free_min,free)
                arrays=[torch.from_numpy(scale.transform(x[a])).to(device) for a in ix]
                cov=torch.from_numpy(np.stack([scale.covariates(c)]*len(ix))).to(device)
                logits=model(arrays,cov);label=float(r['historical_robust']=='True')
                losses=nn.functional.binary_cross_entropy_with_logits(logits,torch.full_like(logits,label),reduction='none')
                mass=torch.tensor([weights[r['case_id']]*len(a)/len(x) for a in ix],device=device)
                raw=(losses*mass).sum()
                if not torch.isfinite(raw): raise ValueError('Nonfinite loss: STOP')
                (raw*len(train)/ACCUMULATE_CASES).backward();loss_sum+=float(raw.detach().cpu());seen+=len(ix)
            if (ri+1)%ACCUMULATE_CASES==0 or ri+1==len(order):
                guard.allocation(device);nn.utils.clip_grad_norm_(model.parameters(),1.)
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise ValueError('Nonfinite gradient: STOP')
                optimizer.step();optimizer.zero_grad(set_to_none=True)
        record=dict(epoch=epoch,train_family_case_position_weighted_view_BCE=loss_sum,views_seen=seen,
            lr=float(optimizer.param_groups[0]['lr']),seconds=time.monotonic()-began)
        if str(device).startswith('cuda'):
            record.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
        if validation and not pilot:
            probabilities=predict(model,scale,validation,config,device,guard);metric,_,_,_=scores(validation,probabilities)
            record['inner_family_metrics']=metric;score=metric['logloss']
            if score<best_loss-1e-6: best_loss=score;best_epoch=epoch;best_state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
            scheduler.step(score)
        else:
            best_epoch=epoch;best_state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
        history.append(record)
        receipt=dict(status='running',name=name,config=config,seed=seed,history=history,best_epoch=best_epoch,
            fitted_families=scale.fitted_families,train_case_ids=[r['case_id'] for r in train],
            validation_case_ids=[r['case_id'] for r in validation],minimum_observed_cuda_free_bytes=free_min,
            max_epochs=max_epochs,patience=PATIENCE,seconds=time.monotonic()-began,pilot=pilot,stop_reason=stop,
            scientific_post_review_accepted=False,fresh_POST_required=True)
        save(path,receipt)
        if validation and not pilot and fixed_epochs is None and epoch-best_epoch>=PATIENCE:
            stop='fixed_inner_family_LL_plateau';break
    model.load_state_dict(best_state);receipt.update(status='complete',stop_reason=stop,seconds=time.monotonic()-began)
    save(path,receipt)
    if not pilot:
        target=CACHE/'checkpoints'/f'{name}.pt';target.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(state=best_state,mean=scale.mean,std=scale.std,coordinate_mass=scale.coordinate_mass,cmean=scale.cmean,cstd=scale.cstd,
            fitted_families=scale.fitted_families,receipt=receipt),target)
    return model,scale,receipt

def paired_ci(y,p,reference,seed=1042,repeats=5000):
    """Paired family bootstrap of fixed predictions; diagnostic uses inner validation.

    Conditional CI omits same-inner checkpoint optimism, split choice, retraining
    and multiplicity; it is not outer-test/OOF evidence for the diagnostic.
    """
    rng=np.random.default_rng(seed);classes=[np.flatnonzero(y==k) for k in (0,1)];values=[]
    for _ in range(repeats):
        ix=np.concatenate([rng.choice(a,len(a),replace=True) for a in classes])
        values.append(np.mean((p[ix]>=.5)==y[ix])-np.mean((reference[ix]>=.5)==y[ix]))
    return dict(delta_accuracy=float(np.mean((p>=.5)==y)-np.mean((reference>=.5)==y)),
        ci95=np.quantile(values,[.025,.975]).tolist(),unit='family',fixed_predictions=True,
        limitation='does not include same-inner checkpoint optimism, split selection, retraining, cross-validation or multiplicity uncertainty')
