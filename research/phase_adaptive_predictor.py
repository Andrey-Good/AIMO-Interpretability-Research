"""Train-only transforms, small depth GRU/MLP and per-epoch diagnostics.

The GRU axis is retained decoder blocks in original order, never tokens. All
phase/stat/channel fields enter a learned linear map shared across blocks. In
joint models this mixes geometry and h; preservation after compression is not
guaranteed. MLP pools projected blocks (an explicit small orderless baseline).
Case BCE coefficients sum equally per family. Inference averages probabilities
within family, followed by family logloss. All selection uses inner families.
"""
from __future__ import annotations
import copy
from collections import Counter
import hashlib
import time
import traceback
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from research.length_removed_predictor import family_points,metrics,family_loss,labels,matched_families
from research.phase_adaptive_support import CACHE,FREEZE,canonical,code_hashes,digest,gpu_gate,journal,read,save,require_fit_permission,atomic_replace

def weights(rows):
    n=Counter(r['family_id'] for r in rows)
    return np.array([len(rows)/(len(n)*n[r['family_id']]) for r in rows],np.float32)
def inner_splits(rows,indices):
    ids=sorted({rows[i]['family_id'] for i in indices})
    y=[labels([next(rows[i] for i in indices if rows[i]['family_id']==f)])[0] for f in ids]
    out=[]
    for a,b in StratifiedKFold(3,shuffle=True,random_state=1042).split(ids,y):
        aa={ids[j] for j in a};bb={ids[j] for j in b}
        out.append(([i for i in indices if rows[i]['family_id'] in aa],[i for i in indices if rows[i]['family_id'] in bb]))
    return out
def signed_log(x):return np.sign(x)*np.log1p(np.abs(x.astype(np.float64)))
def logged_tensor(view,index):
    return view.logged_tensor(index) if hasattr(view,'logged_tensor') else signed_log(view.tensor(index))
def fit_scale(view,indices):
    rows=[view.rows[i] for i in indices];w=weights(rows);w=w/w.sum()
    first=view.tensor(indices[0]);width=first.shape[1]
    sums=np.zeros(width);squares=np.zeros(width);den=np.zeros(width)
    cov=[]
    for i,weight in zip(indices,w):
        x=logged_tensor(view,i);valid=np.isfinite(x)
        sums+=weight*np.where(valid,x,0).sum(0)/len(x)
        squares+=weight*np.where(valid,x*x,0).sum(0)/len(x)
        den+=weight*valid.mean(0);cov.append(view.covariates(i))
    mean=sums/np.maximum(den,1e-12);variance=squares/np.maximum(den,1e-12)-mean*mean
    scale=np.maximum(np.sqrt(np.maximum(variance,0)),1e-3)
    cov=np.array(cov);cm=(cov*w[:,None]).sum(0);cs=np.maximum(np.sqrt(((cov-cm)**2*w[:,None]).sum(0)),1e-3)
    return dict(mean=mean,scale=scale,cov_mean=cm,cov_scale=cs,
                fitted_families=sorted({r['family_id'] for r in rows}),all_missing=den==0)
def transform(view,indices,state):
    shape=view.tensor(indices[0]).shape
    x=np.empty((len(indices),)+shape,np.float32);c=np.empty((len(indices),len(state['cov_mean'])),np.float32)
    for j,i in enumerate(indices):
        raw=logged_tensor(view,i);z=(raw-state['mean'])/state['scale']
        x[j]=np.clip(np.where(np.isfinite(z),z,0),-20,20)
        c[j]=np.clip((view.covariates(i)-state['cov_mean'])/state['cov_scale'],-20,20)
    if not np.isfinite(x).all() or not np.isfinite(c).all():raise ValueError('Nonfinite transformed input')
    return torch.from_numpy(x),torch.from_numpy(c)
def resident_bytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors if t is not None)
def cache_memory_plan(tensors,model,free_bytes,total_bytes):
    cache=resident_bytes(tensors);parameters=sum(p.numel()*p.element_size() for p in model.parameters())
    x=tensors[0];batch=min(16,len(x))*x[0].numel()*x.element_size()
    # Params, gradients, Adam states, best copy + serialization buffers; reserve
    # two indexed input batches and512MiB for CUDA workspace/fragmentation.
    working=parameters*10+batch*2+512*1024**2
    available=free_bytes-2500*1024**2
    if cache+working>available:raise RuntimeError('GPU resident cache/model/workspace estimate would compromise 2500MiB reserve')
    return dict(cache_bytes=cache,model_parameter_bytes=parameters,working_allowance_bytes=working,
        required_bytes=cache+working,available_after_reserve_bytes=available,reserve_bytes=2500*1024**2,total_bytes=total_bytes)
def place_cache(tensors,device):
    return tuple(t.to(device) if t is not None else None for t in tensors)
def batch_tensors(tensors,indices,device):
    out=[];idx=torch.as_tensor(indices,dtype=torch.long,device=tensors[0].device)
    for t in tensors:
        if t.device!=tensors[0].device:raise ValueError('Batch tensors must share one cache device')
        out.append(torch.index_select(t,0,idx).to(device))
    return tuple(out)
class Head(nn.Module):
    def __init__(self,width,covwidth,cfg):
        super().__init__();self.kind=cfg['architecture'];compress=cfg.get('compression',32)
        self.project=nn.Sequential(nn.Linear(width,compress),nn.GELU()) if width>compress else nn.Identity()
        dim=min(width,compress)
        if self.kind=='gru':self.depth=nn.GRU(dim,cfg.get('hidden',16),batch_first=True);dim=cfg.get('hidden',16)
        self.head=nn.Sequential(nn.Linear(dim+covwidth,cfg.get('hidden',16)),nn.GELU(),
                                nn.Dropout(cfg.get('dropout',.1)),nn.Linear(cfg.get('hidden',16),1))
    def forward(self,x,c):
        z=self.project(x)
        if self.kind=='gru':_,h=self.depth(z);z=h[-1]
        else:z=z.mean(1)
        return self.head(torch.cat((z,c),1)).squeeze(-1)
def probability(model,x,c,device,batch=16):
    model.eval();p=[]
    with torch.no_grad():
        for start in range(0,len(x),batch):p.extend(torch.sigmoid(model(x[start:start+batch].to(device),c[start:start+batch].to(device))).cpu().tolist())
    p=np.asarray(p)
    if not np.isfinite(p).all():raise ValueError('Nonfinite probability')
    return p
def derive_refit_schedule(diagnostics,target_epochs):
    if len(diagnostics)!=3 or target_epochs<1:raise ValueError('Three inner traces and positive refit epochs required')
    traces=[]
    for d in diagnostics:
        trace=[float(r['lr']) for r in d['history']]
        if not trace or not np.isfinite(trace).all() or min(trace)<=0:raise ValueError('Invalid inner learning-rate trace')
        traces.append(trace[:target_epochs]+[trace[-1]]*max(0,target_epochs-len(trace)))
    # Median pointwise, extending shorter traces by their last LR. No outer input.
    return np.median(np.array(traces),axis=0).tolist()
def refit_epoch_count(diagnostics):
    if len(diagnostics)!=3 or any(d['best_epoch']<1 for d in diagnostics):raise ValueError('Three positive inner best epochs required')
    return max(1,int(np.median([d['best_epoch'] for d in diagnostics])))
def replay_lr(optimizer,schedule,epoch):
    if epoch<1 or epoch>len(schedule):raise ValueError('Refit epoch outside frozen inner-derived schedule')
    lr=float(schedule[epoch-1])
    if not np.isfinite(lr) or lr<=0:raise ValueError('Nonfinite/nonpositive frozen refit LR')
    for g in optimizer.param_groups:g['lr']=lr
    return lr
def _fit(view,train,validation,cfg,device,limit,folder,seed,target_epochs=None,refit_schedule=None):
    tr=[view.rows[i] for i in train];vr=[view.rows[i] for i in validation]
    state=fit_scale(view,train);np.savez(folder/'transform.npz',**{k:v for k,v in state.items() if isinstance(v,np.ndarray)})
    tx,tc=transform(view,train,state);vx,vc=transform(view,validation,state) if validation else (None,None)
    y=labels(tr);w=weights(tr)
    if cfg['architecture']=='logistic':
        if cfg['group']!='counts':raise ValueError('Logistic baseline only counts/length')
        limit.check();model=LogisticRegression(C=cfg.get('C',1),solver='liblinear',max_iter=5000,random_state=seed)
        model.fit(tc.numpy(),y,sample_weight=w)
        if np.any(model.n_iter_>=model.max_iter):raise RuntimeError('Baseline solver reached iteration cap; not converged')
        p=model.predict_proba(vc.numpy())[:,1] if validation else None
        import pickle
        with (folder/'model.pkl').open('wb') as f:pickle.dump(model,f)
        return p,dict(best_epoch=0,epochs=0,stop_reason='solver_converged',history=[],fitted_families=state['fitted_families'],parameters=int(model.coef_.size+1))
    torch.manual_seed(seed)
    if device=='cuda':torch.cuda.manual_seed_all(seed)
    model=Head(tx.shape[-1],tc.shape[-1],cfg)
    ty=torch.tensor(y,dtype=torch.float32);tw=torch.tensor(w)
    placement_started=time.perf_counter();memory=None
    if device=='cuda':
        torch.cuda.empty_cache();gpu=gpu_gate();torch.cuda.reset_peak_memory_stats()
        memory=cache_memory_plan((tx,tc,vx,vc,ty,tw),model,gpu['free_bytes'],gpu['total_bytes'])
    tx,tc,vx,vc,ty,tw=place_cache((tx,tc,vx,vc,ty,tw),device)
    model=model.to(device)
    if device=='cuda':torch.cuda.synchronize()
    placement_seconds=time.perf_counter()-placement_started
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.get('lr',.001),weight_decay=cfg.get('weight_decay',.01))
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=20,threshold=1e-4)
    rng=np.random.default_rng(seed)
    maxepochs=target_epochs if target_epochs is not None else cfg.get('max_epochs',400)
    if target_epochs is not None and (validation or refit_schedule is None or len(refit_schedule)!=maxepochs):
        raise ValueError('Outer refit needs exactly inner-derived LR schedule and no validation')
    minepochs=cfg.get('min_epochs',80);best=float('inf');bestepoch=0;beststate=None;history=[]
    stop='refit_inner_derived_epochs' if target_epochs is not None else 'not_converged_epoch_budget'
    for epoch in range(1,maxepochs+1):
        epoch_started=time.perf_counter()
        limit.check(reserve=3600);model.train();order=torch.as_tensor(rng.permutation(len(tx)),device=tx.device);running=0
        if refit_schedule is not None:replay_lr(optimizer,refit_schedule,epoch)
        elif epoch<=10:
            for g in optimizer.param_groups:g['lr']=cfg.get('lr',.001)*epoch/10
        for start in range(0,len(order),16):
            limit.check(reserve=3600);ii=order[start:start+16];optimizer.zero_grad(set_to_none=True)
            bx,bc,by,bw=batch_tensors((tx,tc,ty,tw),ii,device)
            logits=model(bx,bc)
            loss=(nn.functional.binary_cross_entropy_with_logits(logits,by,reduction='none')*bw).sum()/len(tx)
            if not torch.isfinite(loss):raise ValueError('NaN/Inf training loss; series must stop')
            # Full-epoch weighted objective; scale gradient to comparable batch objective.
            (loss*len(tx)/len(ii)).backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step();running+=float(loss.detach().cpu())
        pt=probability(model,tx,tc,device);trainll=family_loss(tr,pt)
        pv=probability(model,vx,vc,device) if validation else None
        val=family_loss(vr,pv) if validation else None
        record=dict(epoch=epoch,train_weighted_bce=running,train_family_logloss=trainll,
                    inner_validation_family_logloss=val,lr=optimizer.param_groups[0]['lr'])
        if device=='cuda':
            free,total=torch.cuda.mem_get_info()
            record['gpu_memory']=dict(free_bytes=free,total_bytes=total,allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if free<2500*1024**2:raise RuntimeError('Actual epoch GPU free memory below2500MiB reserve; stop')
        if validation:
            _,yy,pp=family_points(vr,pv);record['inner_validation_metrics']=metrics(yy,pp)
            # Diagnostic minimum controls when to stop; every epoch is eligible.
            if val<best-1e-4:best=val;bestepoch=epoch;beststate=copy.deepcopy(model.state_dict())
            if epoch>10:schedule.step(val)
        history.append(record)
        record['epoch_seconds_excluding_history_checkpoint_write']=time.perf_counter()-epoch_started
        save(folder/'history.json',history)
        # Last checkpoint survives interrupted fits and includes optimizer, RNG, traces.
        checkpoint_tmp=folder/'last.pt.tmp'
        torch.save(dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        scheduler=schedule.state_dict(),numpy_rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),best_model=beststate,best_epoch=bestepoch,
                        cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None,
                        best_validation_logloss=best,config=cfg),checkpoint_tmp)
        atomic_replace(checkpoint_tmp,folder/'last.pt')
        record['epoch_seconds_including_history_checkpoint_write']=time.perf_counter()-epoch_started
        save(folder/'history.json',history)
        if validation and epoch>=minepochs and epoch-bestepoch>=cfg.get('patience',50):stop='validation_plateau';break
    if validation and beststate is not None:model.load_state_dict(beststate)
    torch.save(dict(model=model.state_dict(),config=cfg,selected_epoch=bestepoch if validation else maxepochs),folder/'best.pt')
    p=probability(model,vx,vc,device) if validation else None
    tail=history[-20:];trainchange=tail[0]['train_family_logloss']-tail[-1]['train_family_logloss']
    diag=dict(best_epoch=bestepoch if validation else maxepochs,epochs=len(history),stop_reason=stop,
        train_plateau=abs(trainchange)<.001,validation_plateau=stop=='validation_plateau',
        overfit=bool(validation and tail[-1]['inner_validation_family_logloss']>best+.02 and trainchange>.001),
        history=history,fitted_families=state['fitted_families'],parameters=sum(p.numel() for p in model.parameters()),
        resident_cache=True,cache_memory_plan=memory,cache_placement_seconds=placement_seconds,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else 0)
    del model,optimizer,schedule,beststate,tx,tc,vx,vc,ty,tw,bx,bc,by,bw
    if device=='cuda':torch.cuda.empty_cache()
    return p,diag
def cached_fit(view,train,validation,cfg,device,limit,context,seed=42,target_epochs=None,refit_schedule=None):
    identity=dict(config=cfg,train_case_ids=[view.rows[i]['case_id'] for i in train],
        validation_case_ids=[view.rows[i]['case_id'] for i in validation],context=context,seed=seed,target_epochs=target_epochs,refit_schedule=refit_schedule,
        input_freeze_sha256=digest(FREEZE),code_hashes=code_hashes(),preparation_receipt_sha256=digest(CACHE/'preparation-receipt.json'))
    key=hashlib.sha256(canonical(identity).encode()).hexdigest();folder=CACHE/'fits'/key;path=folder/'receipt.json'
    if path.exists():
        old=read(path)
        if old['identity']!=identity or old['status']!='completed':raise RuntimeError('Incomplete exact fit: inspect checkpoint and cause; no silent retry')
        return np.array(old['probabilities']) if old['probabilities'] is not None else None,old['diagnostics'],key
    require_fit_permission(context,cfg)
    folder.mkdir(parents=True);start=time.time();receipt=dict(status='started',identity=identity,started_unix=start,attempt_id=key)
    save(path,receipt);journal(dict(attempt_id=key,status='started',context=context))
    try:
        p,diag=_fit(view,train,validation,cfg,device,limit,folder,seed,target_epochs,refit_schedule)
        receipt.update(status='completed',finished_unix=time.time(),seconds=time.time()-start,
            probabilities=p.tolist() if p is not None else None,diagnostics=diag)
        save(path,receipt);journal(dict(attempt_id=key,status='completed',seconds=receipt['seconds'],context=context))
        return p,diag,key
    except BaseException as error:
        receipt.update(status='failed',finished_unix=time.time(),seconds=time.time()-start,error_type=type(error).__name__,
                       error=str(error),traceback=traceback.format_exc(),checkpoint_available=(folder/'last.pt').exists())
        save(path,receipt);journal(dict(attempt_id=key,status='failed',error=str(error)));raise
def predict_checkpoint(view,train,test,cfg,attempt_id,device):
    folder=CACHE/'fits'/attempt_id
    with np.load(folder/'transform.npz') as d:state={k:d[k] for k in d.files}
    x,c=transform(view,test,state)
    if cfg['architecture']=='logistic':
        import pickle
        with (folder/'model.pkl').open('rb') as f:model=pickle.load(f)
        return model.predict_proba(c.numpy())[:,1]
    model=Head(x.shape[-1],c.shape[-1],cfg).to(device)
    model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=False)['model'])
    return probability(model,x,c,device)
def synthetic_checks():
    cfg=dict(architecture='gru',hidden=8,compression=8,dropout=0)
    model=Head(13,4,cfg);x=torch.ones(2,36,13);c=torch.zeros(2,4)
    assert model(x,c).shape==(2,)
    cfg['architecture']='mlp';assert Head(13,0,cfg)(x,torch.empty(2,0)).shape==(2,)
    rr=[dict(family_id=str(i//2),historical_robust='True') for i in range(4)]
    assert np.allclose(weights(rr),1)
    ids,y,p=family_points(rr,[.1,.3,.6,.8]);assert np.allclose(p,[.2,.7])
    return dict(depth_gru_36_blocks=True,mlp_forward=True,equal_family_coefficients=True,family_probability_aggregation=True,scientific_fits=0)
